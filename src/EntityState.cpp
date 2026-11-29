#include "EntityState.hpp"
#include "Submarine.hpp"
#include "Constants.hpp"
#include <cmath>

namespace {
void steer(Submarine& e, int action, float strength) {
    switch (action) {
        case 0: e.addVelocity({0.f, -PLAYER_ACCEL * strength}); break;   // up
        case 1: e.addVelocity({0.f,  PLAYER_ACCEL * strength}); break;   // down
        case 2: e.addVelocity({-PLAYER_ACCEL * strength, 0.f}); break;   // left
        case 3: e.addVelocity({ PLAYER_ACCEL * strength, 0.f}); break;   // right
        default: break;                                                  // 4 = none
    }
}
}  // namespace

// ─── NormalState ─────────────────────────────────────────────────────────────
bool NormalState::handleInput(Submarine& entity, int action, bool dashRequested) noexcept {
    steer(entity, action, 1.f);

    if (dashRequested && entity.dashAvailable()) {
        Vec2 vel = entity.velocity();
        if (vel.length() < 0.5f) entity.setVelocity({PLAYER_MAX_SPEED, 0.f});   // dash from rest: go right
        const Vec2 boosted = entity.velocity();
        entity.setVelocity({boosted.x * DASH_VEL_MULTIPLIER, boosted.y * DASH_VEL_MULTIPLIER});
        entity.startDashCooldown();
        entity.changeState(std::make_unique<DashState>(DASH_IFRAME_FRAMES));   // destroys *this
        return true;
    }
    return false;
}

void NormalState::update(Submarine& entity) noexcept {
    Vec2 vel = entity.velocity();
    vel.x *= PLAYER_DRAG;
    vel.y *= PLAYER_DRAG;
    const float len = vel.length();
    if (len > PLAYER_MAX_SPEED) {
        const float inv = PLAYER_MAX_SPEED / len;
        vel.x *= inv;
        vel.y *= inv;
    }
    entity.setVelocity(vel);
    entity.integratePosition();
    entity.clampToWorld();
}

// ─── DashState ────────────────────────────────────────────────────────────────
bool DashState::handleInput(Submarine& entity, int action, bool /*dashRequested*/) noexcept {
    steer(entity, action, 0.25f);   // reduced steering; cannot start another dash
    return false;
}

void DashState::update(Submarine& entity) noexcept {
    if (m_framesLeft <= 0) {
        // Immunity window is over: become NormalState and run this tick's physics as such.
        // (Run NormalState's physics directly: Submarine::update() would tick the cooldown twice.)
        entity.changeState(std::make_unique<NormalState>());   // destroys *this; no member access below
        NormalState().update(entity);
        return;
    }
    --m_framesLeft;
    Vec2 vel = entity.velocity();
    vel.x *= PLAYER_DRAG;
    vel.y *= PLAYER_DRAG;
    entity.setVelocity(vel);
    entity.integratePosition();
    entity.clampToWorld();
}
