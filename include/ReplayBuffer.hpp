#pragma once
// ─── ReplayBuffer.hpp ─────────────────────────────────────────────────────────
// Fixed-capacity ring buffer of semi-Markov transitions, stored in flat arrays.
// Torch-free. Sampling is uniform WITHOUT replacement and costs O(batch), not
// O(buffer): it uses Floyd's algorithm instead of shuffling an index vector of
// the whole buffer.
//
// A transition is one held action:
//   state s_t, action a_t, discounted return R = sum_{i<k} gamma^i r_{t+i},
//   duration k (frames), terminated flag, and the observation s_{t+k} that
//   follows the last held frame (for a truncated episode: the final observation).
#include "Rng.hpp"
#include "RLConfig.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Level (1..3) encoded in the one-hot of observation entries 0..2 (ObservationSchema.hpp); 1 if none is set.
inline int levelOfState(const float* s) noexcept {
    return (s[2] > s[0] && s[2] > s[1]) ? 3 : ((s[1] > s[0]) ? 2 : 1);
}

struct Batch {
    std::size_t n = 0;
    std::vector<float>        states, nextStates;   // n * STATE_DIM
    std::vector<std::int64_t> actions;              // n
    std::vector<float>        returns;              // R
    std::vector<std::int32_t> durations;            // k
    std::vector<float>        terminated;           // 1 = no bootstrapping
    std::vector<std::uint32_t> slots;               // physical buffer slots (tests / diagnostics)
    std::vector<std::uint8_t>  levels;              // level 1..3 of every sample (diagnostics)

    void resize(std::size_t count) {
        n = count;
        levels.resize(count);
        states.resize(count * RLConfig::STATE_DIM);
        nextStates.resize(count * RLConfig::STATE_DIM);
        actions.resize(count); returns.resize(count); durations.resize(count);
        terminated.resize(count); slots.resize(count);
    }
};

class ReplayBuffer {
public:
    explicit ReplayBuffer(std::size_t capacity = RLConfig::BUFFER_CAPACITY, std::uint64_t seed = RLConfig::RANDOM_SEED)
        : m_capacity(capacity), m_rng(seed),
          m_states(capacity * RLConfig::STATE_DIM), m_next(capacity * RLConfig::STATE_DIM),
          m_actions(capacity), m_returns(capacity), m_durations(capacity), m_terminated(capacity) {
        if (capacity == 0) throw std::invalid_argument("ReplayBuffer: capacity must be > 0");
    }

    void setSeed(std::uint64_t seed) { m_rng.seed(seed); }

    // Overwrites the oldest entry when full.
    void push(const float* state, int action, float ret, int frames, bool terminated, const float* nextState) {
        if (frames < 1) throw std::invalid_argument("ReplayBuffer::push: duration must be >= 1");
        const std::size_t i = m_head;
        std::copy(state, state + RLConfig::STATE_DIM, m_states.begin() + i * RLConfig::STATE_DIM);
        std::copy(nextState, nextState + RLConfig::STATE_DIM, m_next.begin() + i * RLConfig::STATE_DIM);
        m_actions[i] = action; m_returns[i] = ret; m_durations[i] = frames; m_terminated[i] = terminated ? 1.f : 0.f;
        m_head = (m_head + 1) % m_capacity;
        if (m_size < m_capacity) ++m_size;
        ++m_pushed;
    }

    std::size_t size() const noexcept { return m_size; }
    std::size_t capacity() const noexcept { return m_capacity; }
    std::uint64_t totalPushed() const noexcept { return m_pushed; }
    bool canSample(std::size_t n) const noexcept { return m_size >= n; }

    // Uniform sample of n distinct slots. The order inside the batch is uniformly random too.
    void sample(std::size_t n, Batch& out) {
        out.resize(n);
        sampleInto(n, out, 0);
    }
    // Same, but writes the n samples at positions [offset, offset + n) of an already sized batch
    // (LevelBalancedReplay assembles one batch from several buffers this way). Consumes exactly the
    // random numbers sample() would.
    void sampleInto(std::size_t n, Batch& out, std::size_t offset) {
        if (m_size < n) throw std::runtime_error("ReplayBuffer::sample: not enough transitions");
        if (offset + n > out.n) throw std::logic_error("ReplayBuffer::sampleInto: batch too small");
        std::vector<std::uint32_t>& scratch = m_scratch;
        scratch.resize(n);
        std::uint32_t* chosen = scratch.data();
        std::size_t count = 0;
        // Floyd: for j = size-n .. size-1 pick t in [0,j]; keep t unless already chosen, else keep j.
        for (std::size_t j = m_size - n; j < m_size; ++j) {
            const std::uint32_t t = m_rng.below(static_cast<std::uint32_t>(j + 1));
            bool seen = false;
            for (std::size_t k = 0; k < count; ++k) if (chosen[k] == t) { seen = true; break; }
            chosen[count++] = seen ? static_cast<std::uint32_t>(j) : t;
        }
        for (std::size_t k = n; k > 1; --k)                     // Fisher-Yates on the n picks only
            std::swap(chosen[k - 1], chosen[m_rng.below(static_cast<std::uint32_t>(k))]);
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t b = offset + k, i = chosen[k];
            std::copy(m_states.begin() + i * RLConfig::STATE_DIM, m_states.begin() + (i + 1) * RLConfig::STATE_DIM,
                      out.states.begin() + b * RLConfig::STATE_DIM);
            std::copy(m_next.begin() + i * RLConfig::STATE_DIM, m_next.begin() + (i + 1) * RLConfig::STATE_DIM,
                      out.nextStates.begin() + b * RLConfig::STATE_DIM);
            out.actions[b] = m_actions[i]; out.returns[b] = m_returns[i];
            out.durations[b] = m_durations[i]; out.terminated[b] = m_terminated[i];
            out.slots[b] = static_cast<std::uint32_t>(i);
            out.levels[b] = static_cast<std::uint8_t>(levelOfState(m_states.data() + i * RLConfig::STATE_DIM));
        }
    }

    // Direct read access for tests.
    int   actionAt(std::size_t slot) const { return static_cast<int>(m_actions.at(slot)); }
    float returnAt(std::size_t slot) const { return m_returns.at(slot); }
    int   durationAt(std::size_t slot) const { return m_durations.at(slot); }
    bool  terminatedAt(std::size_t slot) const { return m_terminated.at(slot) != 0.f; }
    const float* stateAt(std::size_t slot) const { return m_states.data() + slot * RLConfig::STATE_DIM; }
    const float* nextStateAt(std::size_t slot) const { return m_next.data() + slot * RLConfig::STATE_DIM; }

private:
    std::size_t m_capacity, m_head = 0, m_size = 0;
    std::uint64_t m_pushed = 0;
    Rng m_rng;
    std::vector<float> m_states, m_next;
    std::vector<std::int32_t> m_actions;
    std::vector<float> m_returns;
    std::vector<std::int32_t> m_durations;
    std::vector<float> m_terminated;
    std::vector<std::uint32_t> m_scratch;
};
