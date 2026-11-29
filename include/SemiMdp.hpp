#pragma once
// ─── SemiMdp.hpp ──────────────────────────────────────────────────────────────
// Semi-Markov bookkeeping for actions held over several frames, plus the shared
// hold schedule. Torch-free so it can be unit-tested everywhere.
//
// For an action a held for k frames starting in state s_t:
//
//     R_t = sum_{i=0}^{k-1} gamma^i * r_{t+i}              (gamma is per frame)
//     Y_t = R_t                                            if the episode terminated
//     Y_t = R_t + gamma^k * max_a Q_target(s_{t+k}, a)     otherwise
//
// "Otherwise" includes time-limit TRUNCATION: the final observation s_{t+k} is
// stored and bootstrapped from because the state itself is not terminal. If an
// episode ends in the middle of a hold, the partial hold (k' < k frames) is still
// emitted as a transition with k = k'.
#include "ReplayBuffer.hpp"
#include "Rng.hpp"
#include "RLConfig.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

// Accumulates the discounted return of the currently held action.
class HoldAccumulator {
public:
    explicit HoldAccumulator(double gamma = RLConfig::GAMMA) : m_gamma(gamma) {}

    void begin(const float* state, int action) {
        m_state.assign(state, state + RLConfig::STATE_DIM);
        m_action = action; m_return = 0.0; m_pow = 1.0; m_frames = 0; m_active = true;
    }
    void addFrame(float reward) {
        if (!m_active) throw std::logic_error("HoldAccumulator::addFrame without begin()");
        m_return += m_pow * static_cast<double>(reward);
        m_pow *= m_gamma;
        ++m_frames;
    }
    void end() noexcept { m_active = false; }

    bool  active()  const noexcept { return m_active; }
    int   frames()  const noexcept { return m_frames; }
    int   action()  const noexcept { return m_action; }
    float discountedReturn() const noexcept { return static_cast<float>(m_return); }
    const float* state() const noexcept { return m_state.data(); }

private:
    double m_gamma, m_return = 0.0, m_pow = 1.0;
    std::vector<float> m_state;
    int  m_action = 0, m_frames = 0;
    bool m_active = false;
};

// gamma^k
inline float bootstrapDiscount(float gamma, int k) { return static_cast<float>(std::pow(static_cast<double>(gamma), k)); }

// Reference implementation of the semi-MDP target (used by tests and diagnostics).
inline float smdpTarget(float ret, int k, bool terminated, float maxNextQ, float gamma = RLConfig::GAMMA) {
    return terminated ? ret : ret + bootstrapDiscount(gamma, k) * maxNextQ;
}

// Draws action-hold durations in [holdMin, holdMax] from its own seeded stream.
// Training, evaluation and playback all use this, so they hold actions identically.
class ActionHolder {
public:
    ActionHolder(int holdMin, int holdMax, std::uint64_t seed) : m_min(holdMin), m_max(holdMax), m_rng(seed) {
        if (holdMin < 1 || holdMax < holdMin) throw std::invalid_argument("ActionHolder: need 1 <= min <= max");
    }
    void reseed(std::uint64_t seed) { m_rng.seed(seed); m_remaining = 0; }
    bool needsDecision() const noexcept { return m_remaining == 0; }
    // Call right after choosing a new action: draws how many frames it is held.
    int  startHold() { m_remaining = m_rng.range(m_min, m_max); return m_remaining; }
    // Call once per simulated frame.
    void consumeFrame() noexcept { if (m_remaining > 0) --m_remaining; }
    void cancel() noexcept { m_remaining = 0; }
    int  holdMin() const noexcept { return m_min; }
    int  holdMax() const noexcept { return m_max; }
private:
    int m_min, m_max, m_remaining = 0;
    Rng m_rng;
};

// Drives one episode's worth of transitions into a ReplayBuffer. The training loop is:
//
//   if (rec.needsDecision()) rec.begin(obs, policy(obs));       // new held action
//   r = sim.step(rec.action());  sim.observe(next);
//   rec.onFrame(r.reward, next, r.terminated, r.truncated);     // pushes when the hold ends
//
// A transition is pushed when the hold's duration is used up OR the episode ends, even
// in the middle of a hold (the partial hold keeps its true duration). A collision sets
// `terminated`; a time-limit stop sets `truncated`, which is stored as NON-terminal with
// the final observation so the target still bootstraps from it.
class HoldRecorder {
public:
    HoldRecorder(ReplayBuffer& buffer, ActionHolder& holder, double gamma = RLConfig::GAMMA)
        : m_buffer(buffer), m_holder(holder), m_acc(gamma) {}

    bool needsDecision() const noexcept { return m_holder.needsDecision(); }
    int  action() const noexcept { return m_acc.action(); }
    int  begin(const float* state, int action) { m_acc.begin(state, action); return m_holder.startHold(); }

    // Returns true if a transition was stored by this call.
    bool onFrame(float reward, const float* nextState, bool terminated, bool truncated) {
        m_acc.addFrame(reward);
        m_holder.consumeFrame();
        if (m_holder.needsDecision() || terminated || truncated) {
            m_buffer.push(m_acc.state(), m_acc.action(), m_acc.discountedReturn(), m_acc.frames(), terminated, nextState);
            m_acc.end();
            m_holder.cancel();
            return true;
        }
        return false;
    }

private:
    ReplayBuffer&  m_buffer;
    ActionHolder&  m_holder;
    HoldAccumulator m_acc;
};
