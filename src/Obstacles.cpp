#include "Obstacles.hpp"
#include <algorithm>
#include <cmath>

namespace {
constexpr double kPi = 3.14159265358979323846;

void scaleToHeight(SpriteXform& xf, float heightFraction) {
    const float s = (WORLD_H * heightFraction) / static_cast<float>(xf.texH > 0 ? xf.texH : 1);
    xf.scale = {s, s};
}

// Re-entry x for wrapped obstacles: uniformly in [W/2, W).
float reentryX(Rng& rng) {
    const float rangeX = WORLD_W * 0.5f;
    return WORLD_W * 0.5f + static_cast<float>(rng.below(static_cast<std::uint32_t>(rangeX)));
}
}  // namespace

Obstacle::Obstacle(SpriteId id, const CollisionMask& mask, float heightFraction) : m_id(id) {
    m_xf.texW = mask.w;
    m_xf.texH = mask.h;
    scaleToHeight(m_xf, heightFraction);
}

// ─── Sine (urchin) ────────────────────────────────────────────────────────────
float SineObstacle::yAt(float x) noexcept {
    const float w = WORLD_W, h = WORLD_H, half = h * 0.5f;
    if (x <= w * 0.5f)
        return static_cast<float>(half * (1.f - std::sin(kPi / (w * 0.5f) * x)));
    return static_cast<float>(half + std::abs(std::sin(kPi / (w * 0.5f) * (x - w * 0.5f))) * half);
}
void SineObstacle::reset(Rng& rng) {
    const float rangeX = WORLD_W * 0.4f;
    const float x = WORLD_W * 0.6f + static_cast<float>(rng.below(static_cast<std::uint32_t>(rangeX)));
    place(x, yAt(x));
    m_vel = {};
}
void SineObstacle::update(Rng& rng, float speedMult) noexcept {
    const float prevX = m_x, prevY = yAt(m_x);
    float x = m_x - 4.5f * speedMult;
    bool wrapped = false;
    if (x < 0.f) { x = reentryX(rng); wrapped = true; }
    const float y = yAt(x);
    place(x, y);
    m_vel = wrapped ? Vec2{} : Vec2{x - prevX, y - prevY};
}

// ─── Parabolic (crab) ─────────────────────────────────────────────────────────
float ParabolicObstacle::yAt(float x) const noexcept {
    const float w = WORLD_W, h = WORLD_H, half = h * 0.5f;
    const float norm = x / w;
    const float para = 4.f * norm * (1.f - norm);
    return m_movingLeft ? half - half * std::sqrt(std::max(0.f, para))
                        : half + half * std::sqrt(std::max(0.f, para));
}
void ParabolicObstacle::reset(Rng& rng) {
    m_movingLeft = true;
    const float x = reentryX(rng);
    place(x, yAt(x));
    m_vel = {};
}
void ParabolicObstacle::update(Rng& rng, float speedMult) noexcept {
    const float prevX = m_x, prevY = yAt(m_x);
    bool wrapped = false;
    const float speed = 6.f * speedMult;
    float x = m_x;
    if (m_movingLeft) {
        x -= speed;
        if (x < 0.f) m_movingLeft = false;
    } else {
        x += speed;
        if (x > WORLD_W) { m_movingLeft = true; x = reentryX(rng); wrapped = true; }
    }
    const float y = yAt(x);
    place(x, y);
    m_vel = wrapped ? Vec2{} : Vec2{x - prevX, y - prevY};
}

// ─── Secant (octopus) ─────────────────────────────────────────────────────────
float SecObstacle::yAt(float x) noexcept {
    const float w = WORLD_W, h = WORLD_H, half = h * 0.5f;
    const float angle = (static_cast<float>(kPi) / w) * 3.f * x;
    float c = std::cos(angle);
    if (std::abs(c) < 0.05f) c = 0.05f;          // avoid the sec() asymptote
    const float val = (1.f / c) / 6.f;
    return (val > 0) ? (val * h * 0.5f) : (h * 0.5f * (1.f - std::abs(val)) + half);
}
void SecObstacle::reset(Rng& rng) {
    const float x = reentryX(rng);
    place(x, yAt(x));
    m_vel = {};
}
void SecObstacle::update(Rng& rng, float speedMult) noexcept {
    const float prevX = m_x, prevY = yAt(m_x);
    float x = m_x - 2.f * speedMult;
    bool wrapped = false;
    if (x < 0.f) { x = reentryX(rng); wrapped = true; }
    const float y = yAt(x);
    place(x, y);
    m_vel = wrapped ? Vec2{} : Vec2{x - prevX, y - prevY};
}

// ─── Damped sine (fish) ───────────────────────────────────────────────────────
float ExpSineObstacle::yAt(float x) noexcept {
    const float half = WORLD_H * 0.5f, amplitude = WORLD_H * 0.15f;
    return half + amplitude * std::sin(0.01f * x) * std::exp(-0.001f * x);
}
void ExpSineObstacle::reset(Rng& rng) {
    const float x = reentryX(rng);
    place(x, yAt(x));
    m_vel = {};
}
void ExpSineObstacle::update(Rng& rng, float speedMult) noexcept {
    const float prevX = m_x, prevY = yAt(m_x);
    float x = m_x - 4.5f * speedMult;
    bool wrapped = false;
    if (x < 0.f) { x = reentryX(rng); wrapped = true; }
    const float y = yAt(x);
    place(x, y);
    m_vel = wrapped ? Vec2{} : Vec2{x - prevX, y - prevY};
}

// ─── Treasure ─────────────────────────────────────────────────────────────────
namespace { constexpr float kTreasureMargin = 0.15f, kTreasureScale = 0.07f; }

Treasure::Treasure(const MaskLibrary& masks) {
    const CollisionMask& m = masks.get(SpriteId::Treasure);
    m_xf.texW = m.w;
    m_xf.texH = m.h;
    scaleToHeight(m_xf, kTreasureScale);
    m_xf.position = {WORLD_W * 0.5f, WORLD_H * 0.5f};
}

void Treasure::respawn(Rng& rng) {
    const Rect b = m_xf.globalBounds();
    const float minX = WORLD_W * kTreasureMargin, maxX = WORLD_W * (1.f - kTreasureMargin) - b.width;
    const float minY = WORLD_H * kTreasureMargin, maxY = WORLD_H * (1.f - kTreasureMargin) - b.height;
    const std::uint32_t rangeX = static_cast<std::uint32_t>(std::max(1.f, maxX - minX));
    const std::uint32_t rangeY = static_cast<std::uint32_t>(std::max(1.f, maxY - minY));
    m_xf.position = {minX + static_cast<float>(rng.below(rangeX)), minY + static_cast<float>(rng.below(rangeY))};
}

// ─── Starfish field ───────────────────────────────────────────────────────────
void StarfishField::update(Rng& rng, float spawnSpeed, float speedMult) {
    if (rng.below(STARFISH_SPAWN_ONE_IN) == 0) {
        const CollisionMask& m = m_masks->get(SpriteId::Starfish);
        Starfish s;
        s.xf.texW = m.w;
        s.xf.texH = m.h;
        scaleToHeight(s.xf, 0.15f);
        s.xf.origin = {m.w * 0.5f, m.h * 0.5f};      // rotate about the centre
        s.x = WORLD_W;
        s.y = static_cast<float>(rng.below(static_cast<std::uint32_t>(WORLD_H)));
        s.xf.position = {s.x, s.y};
        s.speed = spawnSpeed;
        m_items.push_back(s);
    }
    for (Starfish& s : m_items) {
        const float step = s.speed * speedMult;
        s.x -= step;
        s.xf.rotationDeg += 1.2f * speedMult;
        s.xf.position = {s.x, s.y};
        s.vel = {-step, 0.f};
    }
    m_items.erase(std::remove_if(m_items.begin(), m_items.end(),
                                 [](const Starfish& s) { const Rect b = s.bounds(); return b.left + b.width < 0.f; }),
                  m_items.end());
}

bool StarfishField::collides(const SpriteXform& player, const CollisionMask& playerMask) const {
    const CollisionMask& sm = m_masks->get(SpriteId::Starfish);
    for (const Starfish& s : m_items)
        if (pixelPerfectOverlap(player, playerMask, s.xf, sm)) return true;
    return false;
}
