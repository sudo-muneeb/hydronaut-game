#include "RewardStrategy.hpp"
#include "Constants.hpp"

RewardResult Level1RewardStrategy::calculateReward(const EnvironmentContext& ctx) const {
    RewardResult r;
    if (ctx.lethalCollision) {
        r.reward = -50.f;                 // dominates many survival ticks
        r.end    = RewardEnd::Collision;
        return r;
    }
    r.reward = 0.05f;                     // survival tick
    if (ctx.playerSpeed > 1.0f) r.reward += 0.02f;   // small bonus for moving (counters hiding)
    return r;
}

RewardResult TreasureHuntRewardStrategy::calculateReward(const EnvironmentContext& ctx) const {
    RewardResult r;
    if (ctx.lethalCollision) {
        r.reward = -100.f;                // parity with the treasure bonus
        r.end    = RewardEnd::Collision;
        return r;
    }
    if (ctx.idleTimeoutEnabled && ctx.idleFrames > IDLE_TIMEOUT_FRAMES) {
        r.reward = -50.f;
        r.end    = RewardEnd::IdleTimeout;
        return r;
    }
    if (ctx.prevDistToTreasure > 0.f && ctx.distToTreasure >= 0.f)
        r.reward += (ctx.prevDistToTreasure - ctx.distToTreasure) * 0.3f;   // approach shaping
    if (ctx.treasureCollected) r.reward += 100.f;
    return r;
}
