#include "Submarine.hpp"
#include "Constants.hpp"
#include <algorithm>

static_assert(DASH_COOLDOWN_TICKS == static_cast<int>(DASH_COOLDOWN_SEC * TICKS_PER_SEC),
              "dash cooldown ticks must match the cooldown in seconds");
static_assert(SONAR_COOLDOWN_TICKS == static_cast<int>(SONAR_COOLDOWN_SEC * TICKS_PER_SEC),
              "sonar cooldown ticks must match the cooldown in seconds");

Submarine::Submarine(const CollisionMask& mask) {
    m_xf.texW = mask.w;
    m_xf.texH = mask.h;
    reset();
}

Submarine::Submarine(const Submarine& o)
    : m_xf(o.m_xf), m_vel(o.m_vel), m_dashCooldown(o.m_dashCooldown), m_state(o.m_state->clone()) {}

Submarine& Submarine::operator=(const Submarine& o) {
    if (this != &o) {
        m_xf = o.m_xf; m_vel = o.m_vel; m_dashCooldown = o.m_dashCooldown;
        m_state = o.m_state->clone();
    }
    return *this;
}

void Submarine::reset() {
    const float scale = (WORLD_H * PLAYER_SCALE_FRACTION) / static_cast<float>(m_xf.texH > 0 ? m_xf.texH : 1);
    m_xf.scale    = {scale, scale};
    m_xf.position = {WORLD_W * 0.05f, WORLD_H * 0.5f};
    m_vel         = {0.f, 0.f};
    m_dashCooldown = 0;
    m_state       = std::make_unique<NormalState>();
}

void Submarine::update() noexcept {
    m_state->update(*this);
    if (m_dashCooldown > 0) --m_dashCooldown;
}

Rect Submarine::grazeBounds() const noexcept { return bounds().inflated(GRAZE_INFLATE_PX); }

void Submarine::clampToWorld() noexcept {
    const Rect b = bounds();
    float px = m_xf.position.x, py = m_xf.position.y;
    if (b.left < 0.f)                  { px -= b.left;                          m_vel.x = 0.f; }
    if (b.left + b.width > WORLD_W)    { px -= (b.left + b.width - WORLD_W);    m_vel.x = 0.f; }
    if (b.top < 0.f)                   { py -= b.top;                           m_vel.y = 0.f; }
    if (b.top + b.height > WORLD_H)    { py -= (b.top + b.height - WORLD_H);    m_vel.y = 0.f; }
    m_xf.position = {px, py};
}
