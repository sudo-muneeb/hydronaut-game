#pragma once
// ─── Simulation.hpp ───────────────────────────────────────────────────────────
// The single authoritative game simulation. No SFML, no window, no wall clock,
// no file I/O, no global state: given the same seed and the same actions it
// produces the same trajectory on every run.
//
// Human play, AI playback, training and evaluation all drive this class through
// step(action). Controllers only choose actions.
//
// One tick (step) executes, in this fixed order:
//   1. movement input     direction accelerates the submarine (1/4 strength while dashing)
//   2. ability input      sonar fire OR dash start (sonar wins if both are requested)
//   3. player physics     drag, speed cap, integration, world-boundary clamp, dash/cooldown timers
//   4. obstacle update    all obstacles move, scaled by the sonar slow factor of THIS tick
//   5. sonar timers       the pulse expires / its cooldown counts down
//   6. collision          pixel-perfect; ignored while the dash immunity window is open
//   7. treasure + graze   (levels 2/3) a lethal hit wins over a simultaneous treasure pick-up
//   8. reward             IRewardStrategy decides reward and termination
//   9. time limit         SimConfig::maxSteps ends the episode as TRUNCATED, not terminated
#include "Action.hpp"
#include "CollisionMask.hpp"
#include "Obstacles.hpp"
#include "RewardStrategy.hpp"
#include "RLConfig.hpp"
#include "Submarine.hpp"

#include <cstdint>
#include <memory>
#include <vector>

enum class LevelId : int { Level1 = 1, Level2 = 2, Level3 = 3 };

struct SimConfig {
    LevelId level       = LevelId::Level1;
    int     maxSteps    = 0;       // 0 = unlimited (human play); RL uses RLConfig::MAX_STEPS
    bool    idleTimeout = false;   // experimental rule, OFF in the real game: levels 2/3 end after IDLE_TIMEOUT_FRAMES idle ticks
};

// The official gameplay rules. Human play, AI playback, headless evaluation, training and the
// benchmarks all build their SimConfig here, so they cannot drift apart. The time limit is an
// episode-length setting (0 = unlimited as in the human game; RL runs use RLConfig::MAX_STEPS and
// treat reaching it as TRUNCATION). The idle timeout is NOT an official rule: it is off unless a
// tool is explicitly asked to apply it (--idle-timeout) for an experiment.
inline SimConfig gameplayConfig(LevelId level, int maxSteps = 0, bool idleTimeout = false) {
    SimConfig c;
    c.level = level;
    c.maxSteps = maxSteps;
    c.idleTimeout = idleTimeout;
    return c;
}

enum SimEvent : std::uint32_t {
    EvDashStarted  = 1u << 0,
    EvSonarFired   = 1u << 1,
    EvSonarEnded   = 1u << 2,
    EvTreasure     = 1u << 3,
    EvCollision    = 1u << 4,
    EvGraze        = 1u << 5,
};

enum class EndReason { None, Collision, IdleTimeout, TimeLimit };

struct StepResult {
    float         reward     = 0.f;
    bool          terminated = false;   // genuine end of the MDP (collision, idle timeout): no bootstrapping
    bool          truncated  = false;   // time limit: the state is not terminal, bootstrap from it
    EndReason     reason     = EndReason::None;
    std::uint32_t events     = 0;
    int           grazeCount = 0;
    SpriteId      lethalSprite = SpriteId::Count;   // what killed the player (valid when EvCollision)
    Vec2          lethalCenter;
    bool done() const noexcept { return terminated || truncated; }
};

// Everything the renderer needs for one sprite.
struct DrawItem {
    SpriteId    id;
    SpriteXform xf;
};

class Simulation {
public:
    // `masks` must outlive the simulation (and every copy of it).
    Simulation(const MaskLibrary& masks, const SimConfig& cfg);
    Simulation(const Simulation& o);
    Simulation& operator=(const Simulation& o);

    // Starts a new episode. All state, ability timers and the RNG are reset.
    void reset(std::uint64_t seed);

    // Advances one tick. `action` must satisfy isValidAction (throws std::invalid_argument).
    StepResult step(int action);

    // 56-float observation (ObservationSchema.hpp, state schema 3).
    void observe(float* out) const;
    std::vector<float> observation() const { std::vector<float> v(RLConfig::STATE_DIM); observe(v.data()); return v; }

    // ─── State access (HUD, renderer, tests, diagnostics) ────────────────────
    const SimConfig&  config()   const noexcept { return m_cfg; }
    LevelId           level()    const noexcept { return m_cfg.level; }
    const Submarine&  player()   const noexcept { return m_player; }
    int  tick()                  const noexcept { return m_tick; }
    int  score()                 const noexcept { return m_score; }
    int  grazeScore()            const noexcept { return m_grazeScore; }
    int  treasuresCollected()    const noexcept { return m_treasures; }
    int  idleFrames()            const noexcept { return m_idleFrames; }
    bool hasTreasure()           const noexcept { return m_cfg.level != LevelId::Level1; }
    const Treasure&  treasure()  const noexcept { return m_treasure; }
    bool sonarActive()           const noexcept { return m_sonarActive; }
    bool sonarReady()            const noexcept { return !m_sonarActive && m_sonarCooldown == 0; }
    int  sonarTicksActive()      const noexcept { return m_sonarTicks; }
    int  sonarCooldownTicks()    const noexcept { return m_sonarCooldown; }
    float sonarRadius()          const noexcept { return m_sonarActive ? m_sonarTicks * SONAR_EXPAND_SPEED * TICK_DT : 0.f; }
    Vec2  sonarCenter()          const noexcept { return m_sonarCenter; }
    int  threatCount()           const;            // obstacles currently in play
    // Level 1 only (0 elsewhere): progress of the spawn-speed ramp, min(tick, 499) / 499. Observation index 55.
    float difficultyProgress()   const noexcept;
    // Level 1 only (0 elsewhere): predicted danger D in [0,1], a pure function of the current
    // state (positions and velocities of the submarine and of EVERY starfish, not only the 8
    // observed). For each starfish the relative motion is extrapolated at constant velocity over
    // the next DANGER_HORIZON_TICKS ticks, the closest approach is measured in units of the
    // sum of the two half-extents (1 = bounding boxes touch), and
    //     danger_i = gate(position) * exp(-(closest_approach / 1.5)^2),   D = max_i danger_i,
    // where gate fades a starfish out once it is more than one contact length behind the submarine.
    // Used only for the optional potential-based reward shaping Phi(s) = -beta * D in train_hydronaut.
    float dangerLevel()          const noexcept;
    void collectDrawItems(std::vector<DrawItem>& out) const;   // back-to-front order

    // FNV-1a hash of every piece of dynamic state including the RNG. Equal hashes
    // after equal inputs is the determinism/restore criterion used by the tests.
    std::uint64_t stateHash() const;

private:
    friend struct SimulationTestAccess;   // tests place hazards/treasure deterministically
    struct Threat { Vec2 center, vel; float dist2; };

    void  updateLevel(float speedMult);
    bool  lethalHit(SpriteId& sprite, Vec2& center) const;
    float level1SpawnSpeed() const;
    template <class F> void forEachThreat(F&& f) const;

    const MaskLibrary*  m_masks;
    SimConfig           m_cfg;
    std::shared_ptr<const IRewardStrategy> m_reward;

    Rng                 m_rng;
    Submarine           m_player;
    Treasure            m_treasure;
    StarfishField       m_starfish;
    std::vector<std::unique_ptr<Obstacle>> m_obstacles;   // levels 2 and 3 (two each)

    int   m_tick = 0, m_score = 0, m_grazeScore = 0, m_treasures = 0, m_idleFrames = 0;
    float m_prevDistToTreasure = -1.f;

    bool  m_sonarActive = false;
    int   m_sonarTicks = 0, m_sonarCooldown = 0;
    Vec2  m_sonarCenter;
};
