#pragma once
// ─── ObservationSchema.hpp ────────────────────────────────────────────────────
// Meaning of every index of the 56-float observation, state schema version 3.
// The layout is identical in all three levels; a level only changes which
// entries are non-zero. Every value is finite and clamped (ranges below).
//
// Schema 3 = schema 2 (indices 0..54, unchanged) + one appended feature (index 55).
// A schema-2 network therefore sees exactly its old input when given the first 55 floats
// of a schema-3 observation; that is how the schema-2 baseline is evaluated.
//
//  index   feature                                   range
//  0..2    level one-hot (L1, L2, L3)                {0,1}
//  3, 4    player centre x / WORLD_W, y / WORLD_H    [0,1]
//  5, 6    player velocity / PLAYER_MAX_SPEED        [-1,1] (saturates while dashing)
//  7       dash invulnerability left, ticks / 10     [0,1]
//  8       dash cooldown left, ticks / 180           [0,1]  (0 = ready)
//  9       sonar slow-down left, fraction            [0,1]  (0 = inactive)
//  10      sonar cooldown, fraction                  [0,1]  (1 while active, 0 = ready)
//  11      idle ticks / IDLE_TIMEOUT_FRAMES          [0,1]
//  12      treasure present (levels 2, 3)            {0,1}
//  13, 14  treasure centre - player centre, x/W, y/H [-1,1]  (0 when absent)
//  15..54  8 threat slots x 5 features, nearest first:
//            +0 present {0,1}
//            +1, +2  obstacle centre - player centre, x/WORLD_W, y/WORLD_H   [-1,1]
//            +3, +4  obstacle velocity / THREAT_VEL_NORM (px per tick)       [-1,1]
//          Empty slots are all zero.
//  55      level-1 difficulty progress                [0,1]  (0 in levels 2 and 3)
//            p = min(tick, SCORE_SPEED_THRESHOLD - 1) / (SCORE_SPEED_THRESHOLD - 1)
//          The level-1 spawn speed is 6 * 1.3^(min(tick,499)/100) px/tick (Simulation::level1SpawnSpeed),
//          i.e. log(speed) is exactly linear in p and the ramp stops at p = 1. The 8 visible
//          threats show the speeds already in play; p tells the agent how fast the NEXT starfish
//          will be and how much of the ramp is left. (A raw clamp(tick/500) differs by 0.2 %.)
//
// Schema 1 (the original layout) differed per level: index 0 was 0/0.5/1, indices 1-2
// were the viewport size, level 1 carried absolute+relative threat positions but no
// velocities while levels 2/3 carried absolute positions plus velocities, the
// treasure block held absolute coordinates, and "steps since reward" meant
// different things in different levels. Models trained on schema 1 are rejected.
namespace ObsIndex {
constexpr int Level          = 0;    // 3 entries
constexpr int PlayerX        = 3;
constexpr int PlayerY        = 4;
constexpr int PlayerVx       = 5;
constexpr int PlayerVy       = 6;
constexpr int DashInvuln     = 7;
constexpr int DashCooldown   = 8;
constexpr int SonarActive    = 9;
constexpr int SonarCooldown  = 10;
constexpr int Idle           = 11;
constexpr int TreasurePresent= 12;
constexpr int TreasureDx     = 13;
constexpr int TreasureDy     = 14;
constexpr int ThreatBase     = 15;
constexpr int ThreatStride   = 5;
constexpr int ThreatSlots    = 8;
constexpr int ThreatPresent  = 0;    // offsets inside a slot
constexpr int ThreatDx       = 1;
constexpr int ThreatDy       = 2;
constexpr int ThreatVx       = 3;
constexpr int ThreatVy       = 4;
constexpr int Schema2Total   = ThreatBase + ThreatStride * ThreatSlots;   // 55 (schema 2)
constexpr int Difficulty     = Schema2Total;                              // 55 (schema 3)
constexpr int Total          = Difficulty + 1;                            // 56
}  // namespace ObsIndex

constexpr float THREAT_VEL_NORM = 24.f;   // fastest starfish moves 22.3 px/tick
