#include "Policies.hpp"
#include "Constants.hpp"
#include "ObservationSchema.hpp"

#include <cmath>

namespace {
constexpr int Up = 0, Down = 1, Left = 2, Right = 3, None = 4;

// Move along the axis with the larger remaining error; deadband in pixels.
int steerToward(float dxPx, float dyPx, float deadband) {
    if (std::abs(dxPx) < deadband && std::abs(dyPx) < deadband) return None;
    if (std::abs(dxPx) > std::abs(dyPx)) return dxPx > 0 ? Right : Left;
    return dyPx > 0 ? Down : Up;
}
}  // namespace

int HeuristicPolicy::act(const float* o) {
    const bool level1 = o[ObsIndex::Level] > 0.5f;
    const float py = o[ObsIndex::PlayerY];

    // Nearest present threat that is close enough to matter (slots are sorted nearest first).
    for (int i = 0; i < ObsIndex::ThreatSlots; ++i) {
        const float* t = o + ObsIndex::ThreatBase + i * ObsIndex::ThreatStride;
        if (t[ObsIndex::ThreatPresent] < 0.5f) break;
        const float dx = t[ObsIndex::ThreatDx] * WORLD_W;     // obstacle - player, pixels
        const float dy = t[ObsIndex::ThreatDy] * WORLD_H;
        const bool inLane   = std::abs(dy) < 230.f;
        const bool ahead    = level1 ? (dx > -160.f && dx < 520.f) : (std::abs(dx) < 330.f);
        if (!(inLane && ahead)) continue;
        // Flee vertically away from the obstacle, toward the side with more room.
        bool goUp = dy > 0.f;                 // obstacle below -> go up
        if (goUp && py < 0.12f) goUp = false;
        if (!goUp && py > 0.88f) goUp = true;
        return goUp ? Up : Down;
    }

    if (level1) return steerToward(0.f, (0.5f - py) * WORLD_H, 60.f);      // drift back to mid-height
    if (o[ObsIndex::TreasurePresent] > 0.5f)
        return steerToward(o[ObsIndex::TreasureDx] * WORLD_W, o[ObsIndex::TreasureDy] * WORLD_H, 20.f);
    return None;
}
