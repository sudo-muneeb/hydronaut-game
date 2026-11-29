#pragma once
// ─── RewardStrategy.hpp ───────────────────────────────────────────────────────
// Strategy pattern for per-tick rewards. The Simulation builds an
// EnvironmentContext each tick and asks the level's strategy for the reward and
// whether the episode ends; the simulation itself contains no reward constants
// except the sonar-fire bonus (an ability event, see Constants.hpp).
//
// Strategies are stateless and immutable, so one instance can be shared by any
// number of (copied) Simulations.

struct EnvironmentContext {
    float playerSpeed        = 0.f;
    bool  treasureCollected  = false;
    bool  lethalCollision    = false;
    float distToTreasure     = -1.f;   // px, centre to centre
    float prevDistToTreasure = -1.f;   // < 0: no previous distance (episode start / just collected)
    int   idleFrames         = 0;
    bool  idleTimeoutEnabled = false;  // RL protocol flag (SimConfig::idleTimeout)
};

enum class RewardEnd { None, Collision, IdleTimeout };

struct RewardResult {
    float     reward = 0.f;
    RewardEnd end    = RewardEnd::None;
    bool episodeDone() const noexcept { return end != RewardEnd::None; }
};

class IRewardStrategy {
public:
    virtual ~IRewardStrategy() = default;
    virtual RewardResult calculateReward(const EnvironmentContext& ctx) const = 0;
};

// Level 1, pure survival: +0.05 per tick (+0.02 more while moving faster than 1 px/tick),
// -50 and termination on collision.
class Level1RewardStrategy final : public IRewardStrategy {
public:
    RewardResult calculateReward(const EnvironmentContext& ctx) const override;
};

// Levels 2 and 3, treasure hunt:
//   collision            -100, terminal
//   idle timeout         -50, terminal (only when ctx.idleTimeoutEnabled)
//   otherwise            0.3 * (previous distance - current distance) + 100 on treasure
class TreasureHuntRewardStrategy final : public IRewardStrategy {
public:
    RewardResult calculateReward(const EnvironmentContext& ctx) const override;
};
