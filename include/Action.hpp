#pragma once
// ─── Action.hpp ───────────────────────────────────────────────────────────────
// The discrete action space shared by human input, AI policies and the
// simulation: action = direction + 5 * ability.
//   direction: 0 up, 1 down, 2 left, 3 right, 4 none
//   ability  : 0 none, 1 dash, 2 sonar
constexpr int kActionCount = 15;
constexpr int kActionIdle  = 4;

struct DecodedAction {
    int  direction = 4;
    bool dash      = false;
    bool sonar     = false;
};

constexpr DecodedAction decodeAction(int composite) noexcept {
    return {composite % 5, composite / 5 == 1, composite / 5 == 2};
}

constexpr int encodeAction(int direction, bool dash, bool sonar) noexcept {
    return direction + 5 * (sonar ? 2 : (dash ? 1 : 0));   // sonar wins if both are set
}

constexpr bool isValidAction(int a) noexcept { return a >= 0 && a < kActionCount; }
