#pragma once
// ─── EntityState.hpp ──────────────────────────────────────────────────────────
// State Pattern for Submarine.
//
// The entity's per-tick behaviour is delegated to its current IEntityState.
// Transitions are governed by the state objects themselves:
//   NormalState ── dash requested (and off cooldown) ──▶ DashState
//   DashState   ── DASH_IFRAME_FRAMES ticks elapsed ───▶ NormalState
// States are plain data (no SFML, no clocks), so a Submarine can be copied.
#include <memory>

class Submarine;

class IEntityState {
public:
    virtual ~IEntityState() = default;

    // Direction (0 up, 1 down, 2 left, 3 right, 4 none) and dash request for one tick.
    // Returns true if this call started a dash.
    virtual bool handleInput(Submarine& entity, int action, bool dashRequested) noexcept = 0;

    // Physics for one tick (drag, speed cap, integration, boundary clamp).
    virtual void update(Submarine& entity) noexcept = 0;

    virtual bool invulnerable() const noexcept = 0;
    virtual int  framesLeft()   const noexcept { return 0; }
    virtual std::unique_ptr<IEntityState> clone() const = 0;
};

// Cruise mode: water drag, speed cap, directional acceleration, may start a dash.
class NormalState final : public IEntityState {
public:
    bool handleInput(Submarine& entity, int action, bool dashRequested) noexcept override;
    void update(Submarine& entity) noexcept override;
    bool invulnerable() const noexcept override { return false; }
    std::unique_ptr<IEntityState> clone() const override { return std::make_unique<NormalState>(*this); }
};

// Boosted speed and immune to obstacles for exactly `iframes` ticks (the tick the
// dash starts is the first). Steering is at 1/4 strength; no speed cap.
class DashState final : public IEntityState {
public:
    explicit DashState(int iframes) noexcept : m_framesLeft(iframes) {}
    bool handleInput(Submarine& entity, int action, bool dashRequested) noexcept override;
    void update(Submarine& entity) noexcept override;
    bool invulnerable() const noexcept override { return true; }
    int  framesLeft() const noexcept override { return m_framesLeft; }
    std::unique_ptr<IEntityState> clone() const override { return std::make_unique<DashState>(*this); }
private:
    int m_framesLeft;
};
