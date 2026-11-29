#pragma once
#include <cmath>

// ─── World and time base ─────────────────────────────────────────────────────
// The simulation always runs in a fixed 1920x1080 logical world at a fixed
// 60 Hz tick. The SFML front-end scales this world to whatever window it has,
// so human play, AI playback and training share identical mechanics.
constexpr float WORLD_W        = 1920.f;
constexpr float WORLD_H        = 1080.f;
constexpr int   TICKS_PER_SEC  = 60;
constexpr float TICK_DT        = 1.f / 60.f;

// ─── Physics (velocity-based movement) ───────────────────────────────────────
constexpr float PLAYER_ACCEL     = 0.8f;   // velocity added per tick by a direction key
constexpr float PLAYER_DRAG      = 0.92f;  // water resistance multiplier (< 1.0)
constexpr float PLAYER_MAX_SPEED = 9.0f;   // terminal velocity cap (not applied while dashing)
constexpr float PLAYER_SCALE_FRACTION = 0.10f;  // sprite height / world height

// ─── Dash ability ─────────────────────────────────────────────────────────────
constexpr int   DASH_IFRAME_FRAMES   = 10;     // collision-immune ticks, including the tick it starts
constexpr float DASH_VEL_MULTIPLIER  = 4.0f;
constexpr float DASH_COOLDOWN_SEC    = 3.0f;
constexpr int   DASH_COOLDOWN_TICKS  = 180;    // = DASH_COOLDOWN_SEC * 60, counted from the dash start
constexpr float DASH_SHAKE_INTENSITY = 3.0f;
constexpr int   DASH_SHAKE_FRAMES    = 6;

// ─── Graze mechanic (levels 2 and 3) ─────────────────────────────────────────
constexpr float GRAZE_INFLATE_PX = 22.f;
constexpr int   GRAZE_SCORE_PER_FRAME = 1;

// ─── Sonar pulse ability ──────────────────────────────────────────────────────
// Slows every obstacle to SONAR_SLOW_FACTOR while the pulse is active. The pulse
// is active until its ring has expanded to SONAR_MAX_RADIUS; the cooldown starts
// when it ends. All timers count simulation ticks (never wall-clock time).
constexpr float SONAR_EXPAND_SPEED = 220.f;    // ring radius growth, px per second
constexpr float SONAR_MAX_RADIUS   = 350.f;
constexpr float SONAR_SLOW_FACTOR  = 0.30f;
constexpr float SONAR_COOLDOWN_SEC = 5.0f;
constexpr int   SONAR_ACTIVE_TICKS =
    static_cast<int>((SONAR_MAX_RADIUS / (SONAR_EXPAND_SPEED * TICK_DT)) + 0.999f);   // 96
constexpr int   SONAR_COOLDOWN_TICKS = 300;    // = SONAR_COOLDOWN_SEC * 60
constexpr float SONAR_FIRE_BONUS     = 1.0f;   // reward for actually firing the sonar

// ─── Screen shake / hit stop (front-end only) ────────────────────────────────
constexpr float SHAKE_INTENSITY_DEATH = 5.0f;
constexpr int   SHAKE_FRAMES_DEATH    = 10;
constexpr int   HIT_STOP_MS = 500;

// ─── Gameplay tuning ──────────────────────────────────────────────────────────
constexpr int   INITIAL_OBSTACLE_SPEED  = 6;
constexpr int   STARFISH_SPAWN_ONE_IN   = 50;     // per tick
constexpr int   SCORE_SPEED_THRESHOLD   = 500;    // level-1 speed ramp stops here (ticks)
constexpr float SCORE_SPEED_EXPONENT    = 1.3f;
constexpr int   IDLE_TIMEOUT_FRAMES     = 200;    // RL protocol: idle this long ends levels 2/3

// ─── Asset paths ──────────────────────────────────────────────────────────────
constexpr const char* ASSET_FONT         = "assets/Bangers.ttf";
constexpr const char* ASSET_MUSIC        = "assets/back.mp3";

constexpr const char* ASSET_SUBMARINE    = "assets/military-sub.png";
constexpr const char* ASSET_CRAB         = "assets/black-crab.png";
constexpr const char* ASSET_FISH         = "assets/shark.png";
constexpr const char* ASSET_OCTOPUS      = "assets/octopus.png";
constexpr const char* ASSET_TREASURE     = "assets/treasurechest.png";
constexpr const char* ASSET_URCHIN       = "assets/black-urchin.png";
constexpr const char* ASSET_STARFISH     = "assets/star-fish.png";
