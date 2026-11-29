#pragma once
// ─── Submarine.hpp ────────────────────────────────────────────────────────────
// The player entity (context of the State pattern, see EntityState.hpp).
// SFML-free and copyable. All timers count simulation ticks.
#include "CollisionMask.hpp"
#include "Constants.hpp"
#include "EntityState.hpp"
#include "Geometry.hpp"
#include <memory>

class Submarine {
public:
    explicit Submarine(const CollisionMask& mask);
    Submarine(const Submarine& o);
    Submarine& operator=(const Submarine& o);
    Submarine(Submarine&&) noexcept = default;
    Submarine& operator=(Submarine&&) noexcept = default;

    // Back to the start position at rest, NormalState, dash ready.
    void reset();

    // ─── Per-tick interface (called by Simulation::step) ─────────────────────
    // Returns true if the dash started this call.
    bool applyCommand(int action, bool dashRequested) noexcept { return m_state->handleInput(*this, action, dashRequested); }
    void update() noexcept;                       // physics + ability timers

    // ─── Queries ──────────────────────────────────────────────────────────────
    bool  isDashing()           const noexcept { return m_state->invulnerable(); }
    int   dashFramesLeft()      const noexcept { return m_state->framesLeft(); }
    bool  dashAvailable()       const noexcept { return m_dashCooldown == 0; }
    int   dashCooldownTicks()   const noexcept { return m_dashCooldown; }
    Vec2  velocity()            const noexcept { return m_vel; }
    const SpriteXform& xform()  const noexcept { return m_xf; }
    Rect  bounds()              const noexcept { return m_xf.globalBounds(); }
    Rect  grazeBounds()         const noexcept;
    Vec2  center()              const noexcept { return bounds().center(); }

    // ─── Mutators used by the state objects ───────────────────────────────────
    void setVelocity(Vec2 v) noexcept  { m_vel = v; }
    void addVelocity(Vec2 d) noexcept  { m_vel += d; }
    void integratePosition() noexcept  { m_xf.position += m_vel; }
    void clampToWorld() noexcept;
    void startDashCooldown() noexcept  { m_dashCooldown = DASH_COOLDOWN_TICKS; }
    void changeState(std::unique_ptr<IEntityState> s) noexcept { m_state = std::move(s); }

private:
    friend struct SimulationTestAccess;
    SpriteXform m_xf;
    Vec2        m_vel;
    int         m_dashCooldown = 0;
    std::unique_ptr<IEntityState> m_state;
};
