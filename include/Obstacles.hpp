#pragma once
// ─── Obstacles.hpp ────────────────────────────────────────────────────────────
// Simulation-side obstacles, treasure and the level-1 starfish field. No SFML:
// each object owns a SpriteXform (where the sprite is) and the front-end draws a
// sprite with exactly that transform. All randomness comes from the Rng passed
// in; timing is "per tick", so speed multipliers (sonar) apply identically to
// every obstacle in every level.
#include "CollisionMask.hpp"
#include "Constants.hpp"
#include "Geometry.hpp"
#include "Rng.hpp"
#include <memory>
#include <vector>

// ─── Abstract path-following obstacle (levels 2 and 3) ───────────────────────
class Obstacle {
public:
    virtual ~Obstacle() = default;
    virtual void reset(Rng& rng) = 0;
    // One tick. speedMult in [0,1] scales movement (sonar slow-down).
    virtual void update(Rng& rng, float speedMult) noexcept = 0;
    virtual std::unique_ptr<Obstacle> clone() const = 0;

    SpriteId           sprite()   const noexcept { return m_id; }
    const SpriteXform& xform()    const noexcept { return m_xf; }
    Rect               bounds()   const noexcept { return m_xf.globalBounds(); }
    // Per-tick displacement of the sprite (px/tick); zero on the tick it wraps around.
    Vec2               velocity() const noexcept { return m_vel; }

protected:
    friend struct SimulationTestAccess;
    Obstacle(SpriteId id, const CollisionMask& mask, float heightFraction);
    void place(float x, float y) noexcept { m_x = x; m_xf.position = {x, y}; }
    float m_x = 0.f;
    SpriteId    m_id;
    SpriteXform m_xf;
    Vec2        m_vel;
};

// Urchin: moves left along one sine period across the screen; re-enters at 50-100 % of the width.
class SineObstacle final : public Obstacle {
public:
    explicit SineObstacle(const MaskLibrary& masks) : Obstacle(SpriteId::Urchin, masks.get(SpriteId::Urchin), 0.15f) {}
    void reset(Rng& rng) override;
    void update(Rng& rng, float speedMult) noexcept override;
    std::unique_ptr<Obstacle> clone() const override { return std::make_unique<SineObstacle>(*this); }
private:
    static float yAt(float x) noexcept;
};

// Crab: sweeps left along a parabola arc, bounces back right, re-enters at 50-100 %.
class ParabolicObstacle final : public Obstacle {
public:
    explicit ParabolicObstacle(const MaskLibrary& masks) : Obstacle(SpriteId::Crab, masks.get(SpriteId::Crab), 0.15f) {}
    void reset(Rng& rng) override;
    void update(Rng& rng, float speedMult) noexcept override;
    std::unique_ptr<Obstacle> clone() const override { return std::make_unique<ParabolicObstacle>(*this); }
private:
    float yAt(float x) const noexcept;
    bool m_movingLeft = true;
};

// Octopus: follows a clipped secant curve.
class SecObstacle final : public Obstacle {
public:
    explicit SecObstacle(const MaskLibrary& masks) : Obstacle(SpriteId::Octopus, masks.get(SpriteId::Octopus), 0.15f) {}
    void reset(Rng& rng) override;
    void update(Rng& rng, float speedMult) noexcept override;
    std::unique_ptr<Obstacle> clone() const override { return std::make_unique<SecObstacle>(*this); }
private:
    static float yAt(float x) noexcept;
};

// Fish (shark sprite): damped sine wave.
class ExpSineObstacle final : public Obstacle {
public:
    explicit ExpSineObstacle(const MaskLibrary& masks) : Obstacle(SpriteId::Fish, masks.get(SpriteId::Fish), 0.15f) {}
    void reset(Rng& rng) override;
    void update(Rng& rng, float speedMult) noexcept override;
    std::unique_ptr<Obstacle> clone() const override { return std::make_unique<ExpSineObstacle>(*this); }
private:
    static float yAt(float x) noexcept;
};

// ─── Treasure chest ───────────────────────────────────────────────────────────
class Treasure {
public:
    explicit Treasure(const MaskLibrary& masks);
    // Moves to a random position inside the central 70 % of the world.
    void respawn(Rng& rng);
    const SpriteXform& xform() const noexcept { return m_xf; }
    Rect  bounds() const noexcept { return m_xf.globalBounds(); }
private:
    friend struct SimulationTestAccess;
    SpriteXform m_xf;
};

// ─── Level-1 starfish field ───────────────────────────────────────────────────
struct Starfish {
    SpriteXform xf;      // centre-origin, rotating
    float       speed = 0.f;   // px/tick at spawn time, before the sonar multiplier
    Vec2        vel;
    float       x = 0.f, y = 0.f;
    Rect        bounds() const noexcept { return xf.globalBounds(); }
};

class StarfishField {
public:
    explicit StarfishField(const MaskLibrary& masks) : m_masks(&masks) {}
    void reset() { m_items.clear(); }
    // One tick: maybe spawn (1 in STARFISH_SPAWN_ONE_IN) at `spawnSpeed`, move every starfish by
    // speed * speedMult, drop those fully off the left edge.
    void update(Rng& rng, float spawnSpeed, float speedMult);
    bool collides(const SpriteXform& player, const CollisionMask& playerMask) const;
    const std::vector<Starfish>& items() const noexcept { return m_items; }
private:
    friend struct SimulationTestAccess;
    const MaskLibrary*    m_masks;
    std::vector<Starfish> m_items;
};
