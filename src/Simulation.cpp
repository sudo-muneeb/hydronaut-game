#include "Simulation.hpp"
#include "ObservationSchema.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {
float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

struct Fnv {
    std::uint64_t h = 1469598103934665603ULL;
    void bytes(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    }
    void f(float v) { bytes(&v, sizeof v); }
    void i(std::int64_t v) { bytes(&v, sizeof v); }
    void xf(const SpriteXform& x) { f(x.position.x); f(x.position.y); f(x.scale.x); f(x.scale.y); f(x.rotationDeg); }
};
}  // namespace

// ─── Construction / copy ──────────────────────────────────────────────────────
Simulation::Simulation(const MaskLibrary& masks, const SimConfig& cfg)
    : m_masks(&masks)
    , m_cfg(cfg)
    , m_player(masks.get(SpriteId::Submarine))
    , m_treasure(masks)
    , m_starfish(masks)
{
    if (!masks.complete()) throw std::invalid_argument("Simulation: incomplete MaskLibrary");
    switch (cfg.level) {
        case LevelId::Level1:
            m_reward = std::make_shared<Level1RewardStrategy>();
            break;
        case LevelId::Level2:
            m_reward = std::make_shared<TreasureHuntRewardStrategy>();
            m_obstacles.push_back(std::make_unique<SineObstacle>(masks));
            m_obstacles.push_back(std::make_unique<ParabolicObstacle>(masks));
            break;
        case LevelId::Level3:
            m_reward = std::make_shared<TreasureHuntRewardStrategy>();
            m_obstacles.push_back(std::make_unique<SecObstacle>(masks));
            m_obstacles.push_back(std::make_unique<ExpSineObstacle>(masks));
            break;
        default:
            throw std::invalid_argument("Simulation: invalid level");
    }
    reset(0);
}

Simulation::Simulation(const Simulation& o)
    : m_masks(o.m_masks), m_cfg(o.m_cfg), m_reward(o.m_reward), m_rng(o.m_rng), m_player(o.m_player),
      m_treasure(o.m_treasure), m_starfish(o.m_starfish), m_tick(o.m_tick), m_score(o.m_score),
      m_grazeScore(o.m_grazeScore), m_treasures(o.m_treasures), m_idleFrames(o.m_idleFrames),
      m_prevDistToTreasure(o.m_prevDistToTreasure), m_sonarActive(o.m_sonarActive),
      m_sonarTicks(o.m_sonarTicks), m_sonarCooldown(o.m_sonarCooldown), m_sonarCenter(o.m_sonarCenter)
{
    for (const auto& ob : o.m_obstacles) m_obstacles.push_back(ob->clone());
}

Simulation& Simulation::operator=(const Simulation& o) {
    if (this == &o) return *this;
    m_masks = o.m_masks; m_cfg = o.m_cfg; m_reward = o.m_reward; m_rng = o.m_rng;
    m_player = o.m_player; m_treasure = o.m_treasure; m_starfish = o.m_starfish;
    m_obstacles.clear();
    for (const auto& ob : o.m_obstacles) m_obstacles.push_back(ob->clone());
    m_tick = o.m_tick; m_score = o.m_score; m_grazeScore = o.m_grazeScore; m_treasures = o.m_treasures;
    m_idleFrames = o.m_idleFrames; m_prevDistToTreasure = o.m_prevDistToTreasure;
    m_sonarActive = o.m_sonarActive; m_sonarTicks = o.m_sonarTicks;
    m_sonarCooldown = o.m_sonarCooldown; m_sonarCenter = o.m_sonarCenter;
    return *this;
}

void Simulation::reset(std::uint64_t seed) {
    m_rng.seed(seed);
    m_player.reset();
    m_starfish.reset();
    for (auto& ob : m_obstacles) ob->reset(m_rng);
    if (hasTreasure()) m_treasure.respawn(m_rng);
    m_tick = m_score = m_grazeScore = m_treasures = m_idleFrames = 0;
    m_prevDistToTreasure = -1.f;
    m_sonarActive = false;
    m_sonarTicks = m_sonarCooldown = 0;
    m_sonarCenter = {};
}

// ─── Step ─────────────────────────────────────────────────────────────────────
float Simulation::level1SpawnSpeed() const {
    // Speed ramps with elapsed ticks until SCORE_SPEED_THRESHOLD, then stays constant.
    const int t = std::min(m_tick, SCORE_SPEED_THRESHOLD - 1);
    return static_cast<float>(INITIAL_OBSTACLE_SPEED) * std::pow(SCORE_SPEED_EXPONENT, static_cast<float>(t) / 100.f);
}

void Simulation::updateLevel(float speedMult) {
    if (m_cfg.level == LevelId::Level1) m_starfish.update(m_rng, level1SpawnSpeed(), speedMult);
    else for (auto& ob : m_obstacles) ob->update(m_rng, speedMult);
}

bool Simulation::lethalHit(SpriteId& sprite, Vec2& center) const {
    const CollisionMask& pm = m_masks->get(SpriteId::Submarine);
    const SpriteXform& px = m_player.xform();
    if (m_cfg.level == LevelId::Level1) {
        const CollisionMask& sm = m_masks->get(SpriteId::Starfish);
        for (const Starfish& s : m_starfish.items())
            if (pixelPerfectOverlap(px, pm, s.xf, sm)) { sprite = SpriteId::Starfish; center = s.bounds().center(); return true; }
        return false;
    }
    for (const auto& ob : m_obstacles)
        if (pixelPerfectOverlap(px, pm, ob->xform(), m_masks->get(ob->sprite()))) {
            sprite = ob->sprite(); center = ob->bounds().center(); return true;
        }
    return false;
}

StepResult Simulation::step(int action) {
    if (!isValidAction(action)) throw std::invalid_argument("Simulation::step: invalid action " + std::to_string(action));
    StepResult res;
    const DecodedAction a = decodeAction(action);

    // 1-2. input
    m_player.applyCommand(a.direction, false);
    float bonus = 0.f;
    if (a.sonar) {
        if (sonarReady()) {
            m_sonarActive = true;
            m_sonarTicks  = 0;
            m_sonarCenter = m_player.center();
            res.events |= EvSonarFired;
            bonus += SONAR_FIRE_BONUS;
        }
    } else if (a.dash) {
        if (m_player.applyCommand(kActionIdle, true)) res.events |= EvDashStarted;
    }

    // 3. player physics
    m_player.update();

    // 4. obstacles (slow factor of this tick)
    updateLevel(m_sonarActive ? SONAR_SLOW_FACTOR : 1.f);

    // 5. sonar timers
    if (m_sonarActive) {
        if (++m_sonarTicks >= SONAR_ACTIVE_TICKS) {
            m_sonarActive = false;
            m_sonarTicks = 0;
            m_sonarCooldown = SONAR_COOLDOWN_TICKS;
            res.events |= EvSonarEnded;
        }
    } else if (m_sonarCooldown > 0) {
        --m_sonarCooldown;
    }

    // idle tracking (same rule as the original environment)
    const float speed = m_player.velocity().length();
    if (speed < 0.5f) ++m_idleFrames;
    else              m_idleFrames = std::max(0, m_idleFrames - 5);

    // 6. collision
    bool lethal = false;
    if (!m_player.isDashing()) lethal = lethalHit(res.lethalSprite, res.lethalCenter);
    if (lethal) res.events |= EvCollision;

    // 7. graze + treasure (levels 2/3)
    float curDist = -1.f;
    bool collected = false;
    if (hasTreasure()) {
        const Rect core = m_player.bounds(), grazeBox = m_player.grazeBounds();
        for (const auto& ob : m_obstacles) {
            const Rect ob_b = ob->bounds();
            if (!core.intersects(ob_b) && grazeBox.intersects(ob_b)) ++res.grazeCount;
        }
        if (res.grazeCount > 0) {
            res.events |= EvGraze;
            m_score += GRAZE_SCORE_PER_FRAME * res.grazeCount;
            m_grazeScore += GRAZE_SCORE_PER_FRAME * res.grazeCount;
        }
        const Vec2 pc = m_player.center(), tc = m_treasure.bounds().center();
        curDist = Vec2{pc.x - tc.x, pc.y - tc.y}.length();
        collected = !lethal && m_player.bounds().intersects(m_treasure.bounds());
        if (collected) {
            m_treasure.respawn(m_rng);
            ++m_treasures;
            m_score += 10;
            res.events |= EvTreasure;
        }
    }

    // 8. reward / termination
    EnvironmentContext ctx;
    ctx.playerSpeed        = speed;
    ctx.treasureCollected  = collected;
    ctx.lethalCollision    = lethal;
    ctx.distToTreasure     = curDist;
    ctx.prevDistToTreasure = collected ? -1.f : m_prevDistToTreasure;
    ctx.idleFrames         = m_idleFrames;
    ctx.idleTimeoutEnabled = m_cfg.idleTimeout;
    if (hasTreasure()) m_prevDistToTreasure = collected ? -1.f : curDist;

    const RewardResult rr = m_reward->calculateReward(ctx);
    res.reward = rr.reward + bonus;
    if (rr.end != RewardEnd::None) {
        res.terminated = true;
        res.reason = rr.end == RewardEnd::Collision ? EndReason::Collision : EndReason::IdleTimeout;
    }

    // 9. counters and time limit
    if (m_cfg.level == LevelId::Level1) ++m_score;
    ++m_tick;
    if (!res.terminated && m_cfg.maxSteps > 0 && m_tick >= m_cfg.maxSteps) {
        res.truncated = true;
        res.reason = EndReason::TimeLimit;
    }
    return res;
}

// ─── Level-1 difficulty and danger ────────────────────────────────────────────
float Simulation::difficultyProgress() const noexcept {
    if (m_cfg.level != LevelId::Level1) return 0.f;
    const int last = SCORE_SPEED_THRESHOLD - 1;      // the spawn speed stops growing at this tick (level1SpawnSpeed)
    return static_cast<float>(std::min(m_tick, last)) / static_cast<float>(last);
}

namespace {
constexpr int   kDangerHorizonTicks = 60;        // look-ahead of the closest-approach prediction (1 s)
constexpr int   kDangerSampleStep   = 3;         // ticks between predicted positions
constexpr float kDangerScale        = 1.5f;      // closest approach (in contact distances) at which danger = 1/e
constexpr float kStarfishHalfExtent = WORLD_H * 0.15f * 0.5f;   // nominal half size of the starfish sprite
}  // namespace

float Simulation::dangerLevel() const noexcept {
    if (m_cfg.level != LevelId::Level1) return 0.f;
    const Rect pb = m_player.bounds();
    const Vec2 pc = pb.center(), pv = m_player.velocity();
    const float hx = 0.5f * pb.width + kStarfishHalfExtent, hy = 0.5f * pb.height + kStarfishHalfExtent;
    // Where the submarine drifts if the agent did nothing: its velocity decays by PLAYER_DRAG every tick,
    // so after t ticks it has moved v * (1 - drag^t) / (1 - drag) (about 12.5 v at most). Extrapolating the
    // velocity linearly instead would make a dash (4x speed) shift the prediction by 2,000 px.
    float drift[kDangerHorizonTicks / kDangerSampleStep + 1];
    int samples = 0;
    for (int t = 0; t <= kDangerHorizonTicks; t += kDangerSampleStep)
        drift[samples++] = (1.f - std::pow(PLAYER_DRAG, static_cast<float>(t))) / (1.f - PLAYER_DRAG);
    float best = 0.f;
    for (const Starfish& s : m_starfish.items()) {
        const Vec2 c = s.bounds().center();
        const float px = (c.x - pc.x) / hx, py = (c.y - pc.y) / hy;                 // relative position (contact units)
        // A starfish that is already more than one contact length behind the submarine stops counting
        // (smoothly, between 0.5 and 1.0 behind). It also is exactly the zone where the field removes
        // starfish at the left edge, so the potential has no jump when one disappears.
        const float gate = clampf((px + 1.f) / 0.5f, 0.f, 1.f);
        if (gate <= 0.f) continue;
        float closest2 = 1e30f;
        for (int k = 0; k < samples; ++k) {
            const float t = static_cast<float>(k * kDangerSampleStep);
            const float dx = px + (s.vel.x * t - pv.x * drift[k]) / hx;            // starfish keeps its velocity, submarine drifts
            const float dy = py + (s.vel.y * t - pv.y * drift[k]) / hy;
            closest2 = std::min(closest2, dx * dx + dy * dy);
        }
        best = std::max(best, gate * std::exp(-closest2 / (kDangerScale * kDangerScale)));
    }
    return best;
}

// ─── Observation (schema 3) ───────────────────────────────────────────────────
template <class F>
void Simulation::forEachThreat(F&& f) const {
    if (m_cfg.level == LevelId::Level1) {
        for (const Starfish& s : m_starfish.items()) f(s.bounds().center(), s.vel);
    } else {
        for (const auto& ob : m_obstacles) f(ob->bounds().center(), ob->velocity());
    }
}

int Simulation::threatCount() const {
    return m_cfg.level == LevelId::Level1 ? static_cast<int>(m_starfish.items().size())
                                          : static_cast<int>(m_obstacles.size());
}

void Simulation::observe(float* s) const {
    std::fill(s, s + RLConfig::STATE_DIM, 0.f);
    const Vec2 pc = m_player.center();
    const Vec2 pv = m_player.velocity();

    s[ObsIndex::Level + (static_cast<int>(m_cfg.level) - 1)] = 1.f;
    s[ObsIndex::PlayerX]  = clampf(pc.x / WORLD_W, 0.f, 1.f);
    s[ObsIndex::PlayerY]  = clampf(pc.y / WORLD_H, 0.f, 1.f);
    s[ObsIndex::PlayerVx] = clampf(pv.x / PLAYER_MAX_SPEED, -1.f, 1.f);
    s[ObsIndex::PlayerVy] = clampf(pv.y / PLAYER_MAX_SPEED, -1.f, 1.f);
    s[ObsIndex::DashInvuln]   = static_cast<float>(m_player.dashFramesLeft()) / static_cast<float>(DASH_IFRAME_FRAMES);
    s[ObsIndex::DashCooldown] = static_cast<float>(m_player.dashCooldownTicks()) / static_cast<float>(DASH_COOLDOWN_TICKS);
    s[ObsIndex::SonarActive]  = m_sonarActive ? 1.f - static_cast<float>(m_sonarTicks) / static_cast<float>(SONAR_ACTIVE_TICKS) : 0.f;
    s[ObsIndex::SonarCooldown]= m_sonarActive ? 1.f : static_cast<float>(m_sonarCooldown) / static_cast<float>(SONAR_COOLDOWN_TICKS);
    s[ObsIndex::Idle] = clampf(static_cast<float>(m_idleFrames) / static_cast<float>(IDLE_TIMEOUT_FRAMES), 0.f, 1.f);
    s[ObsIndex::Difficulty] = difficultyProgress();

    if (hasTreasure()) {
        const Vec2 tc = m_treasure.bounds().center();
        s[ObsIndex::TreasurePresent] = 1.f;
        s[ObsIndex::TreasureDx] = clampf((tc.x - pc.x) / WORLD_W, -1.f, 1.f);
        s[ObsIndex::TreasureDy] = clampf((tc.y - pc.y) / WORLD_H, -1.f, 1.f);
    }

    // Nearest-8 threats, insertion-sorted (no allocation). Equal distances keep spawn order.
    Threat top[ObsIndex::ThreatSlots];
    int n = 0;
    forEachThreat([&](Vec2 c, Vec2 v) {
        const float dx = c.x - pc.x, dy = c.y - pc.y;
        const Threat t{c, v, dx * dx + dy * dy};
        int pos = n < ObsIndex::ThreatSlots ? n : ObsIndex::ThreatSlots;
        while (pos > 0 && top[pos - 1].dist2 > t.dist2) --pos;
        if (pos >= ObsIndex::ThreatSlots) return;                 // farther than all kept ones
        const int last = n < ObsIndex::ThreatSlots ? n : ObsIndex::ThreatSlots - 1;
        for (int k = last; k > pos; --k) top[k] = top[k - 1];
        top[pos] = t;
        if (n < ObsIndex::ThreatSlots) ++n;
    });
    for (int i = 0; i < n; ++i) {
        float* slot = s + ObsIndex::ThreatBase + i * ObsIndex::ThreatStride;
        slot[ObsIndex::ThreatPresent] = 1.f;
        slot[ObsIndex::ThreatDx] = clampf((top[i].center.x - pc.x) / WORLD_W, -1.f, 1.f);
        slot[ObsIndex::ThreatDy] = clampf((top[i].center.y - pc.y) / WORLD_H, -1.f, 1.f);
        slot[ObsIndex::ThreatVx] = clampf(top[i].vel.x / THREAT_VEL_NORM, -1.f, 1.f);
        slot[ObsIndex::ThreatVy] = clampf(top[i].vel.y / THREAT_VEL_NORM, -1.f, 1.f);
    }
}

// ─── Rendering support / hashing ──────────────────────────────────────────────
void Simulation::collectDrawItems(std::vector<DrawItem>& out) const {
    out.clear();
    if (m_cfg.level == LevelId::Level1) {
        for (const Starfish& s : m_starfish.items()) out.push_back({SpriteId::Starfish, s.xf});
    } else {
        out.push_back({SpriteId::Treasure, m_treasure.xform()});
        for (const auto& ob : m_obstacles) out.push_back({ob->sprite(), ob->xform()});
    }
    out.push_back({SpriteId::Submarine, m_player.xform()});
}

std::uint64_t Simulation::stateHash() const {
    Fnv h;
    h.i(static_cast<int>(m_cfg.level));
    h.i(m_tick); h.i(m_score); h.i(m_grazeScore); h.i(m_treasures); h.i(m_idleFrames);
    h.f(m_prevDistToTreasure);
    h.i(m_sonarActive); h.i(m_sonarTicks); h.i(m_sonarCooldown); h.f(m_sonarCenter.x); h.f(m_sonarCenter.y);
    h.xf(m_player.xform()); h.f(m_player.velocity().x); h.f(m_player.velocity().y);
    h.i(m_player.dashCooldownTicks()); h.i(m_player.isDashing()); h.i(m_player.dashFramesLeft());
    h.xf(m_treasure.xform());
    for (const Starfish& s : m_starfish.items()) { h.xf(s.xf); h.f(s.speed); h.f(s.vel.x); }
    for (const auto& ob : m_obstacles) { h.xf(ob->xform()); h.f(ob->velocity().x); h.f(ob->velocity().y); }
    const std::uint64_t r = m_rng.stateWord();
    h.bytes(&r, sizeof r);
    return h.h;
}
