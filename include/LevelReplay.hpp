#pragma once
// ─── LevelReplay.hpp ──────────────────────────────────────────────────────────
// Level-balanced experience replay. One ReplayBuffer per level (each with its own
// capacity, its own ring, and its own deterministic sampling stream) and a sampler
// that draws a minibatch with the same number of transitions from every level.
//
// Why: level 2 episodes are about four times longer than level 1 and 3 episodes, so a
// single shared buffer sampled uniformly gives level 2 about 62 % of every update. Here
// a batch of 64 is 22/21/21 (the +1 rotates between levels, so over any three batches the
// split is exactly 64 each way) and every level is sampled uniformly WITHOUT replacement
// from its own buffer.
//
// Warm-up: when a level holds fewer transitions than its share (e.g. at the start of a
// sequential curriculum, or a single-level run) the shortfall is handed to the levels that
// still have spare transitions, in a fixed rotating order; the batch is then no longer
// balanced, and Batch::levels / the returned counts report what actually happened. The
// trainer additionally refuses to start learning until every level that is part of the
// schedule has `minPerLevel` transitions, so a normal mixed run never samples unbalanced.
//
// Torch-free.
#include "ReplayBuffer.hpp"
#include "Rng.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

class LevelBalancedReplay {
public:
    static constexpr int kLevels = RLConfig::LEVEL_COUNT;
    using Counts = std::array<std::size_t, kLevels>;

    // `capacityPerLevel` transitions are kept for each level. Level l's sampling stream is
    // deriveSeed(seed, l): independent of the other levels and of everything else.
    explicit LevelBalancedReplay(std::size_t capacityPerLevel = RLConfig::BUFFER_CAPACITY,
                                 std::uint64_t seed = RLConfig::RANDOM_SEED) {
        for (int l = 0; l < kLevels; ++l)
            m_buf[static_cast<std::size_t>(l)] = std::make_unique<ReplayBuffer>(capacityPerLevel, deriveSeed(seed, 100 + static_cast<std::uint64_t>(l)));
    }

    ReplayBuffer&       buffer(int level)       { return *m_buf.at(index(level)); }
    const ReplayBuffer& buffer(int level) const { return *m_buf.at(index(level)); }

    void push(int level, const float* state, int action, float ret, int frames, bool terminated, const float* next) {
        buffer(level).push(state, action, ret, frames, terminated, next);
    }

    std::size_t size(int level) const { return buffer(level).size(); }
    std::size_t capacity(int level) const { return buffer(level).capacity(); }
    std::uint64_t totalPushed(int level) const { return buffer(level).totalPushed(); }
    std::size_t totalSize() const { std::size_t n = 0; for (const auto& b : m_buf) n += b->size(); return n; }

    // How many samples each level would contribute to a batch of n right now (does not
    // consume the rotation or any random number). Throws if fewer than n transitions exist.
    Counts plan(std::size_t n) const { return planFrom(n, m_cursor); }

    // True when every level in `requiredMask` (bit l-1 = level l) holds at least minPerLevel
    // transitions and the buffers together hold at least n.
    bool canSample(std::size_t n, unsigned requiredMask = 0x7u, std::size_t minPerLevel = 1) const {
        for (int l = 1; l <= kLevels; ++l)
            if ((requiredMask >> (l - 1) & 1u) && size(l) < minPerLevel) return false;
        return totalSize() >= n;
    }

    // Draws a batch of n transitions (see the header comment). Returns the per-level counts.
    // out.levels[i] is the level of sample i; samples are grouped by level.
    Counts sample(std::size_t n, Batch& out) {
        const Counts c = planFrom(n, m_cursor);
        out.resize(n);
        std::size_t offset = 0;
        for (int l = 1; l <= kLevels; ++l) {
            const std::size_t k = c[static_cast<std::size_t>(l - 1)];
            if (k > 0) buffer(l).sampleInto(k, out, offset);
            for (std::size_t j = 0; j < k; ++j) out.levels[offset + j] = static_cast<std::uint8_t>(l);   // the buffer a sample came from
            offset += k;
        }
        m_cursor = (m_cursor + n % kLevels) % kLevels;      // rotate who gets the remainder
        ++m_batches;
        for (int l = 0; l < kLevels; ++l) m_drawn[static_cast<std::size_t>(l)] += c[static_cast<std::size_t>(l)];
        return c;
    }

    std::uint64_t batchesDrawn() const noexcept { return m_batches; }
    // Total samples drawn so far from each level.
    const std::array<std::uint64_t, kLevels>& samplesDrawn() const noexcept { return m_drawn; }

private:
    static std::size_t index(int level) {
        if (level < 1 || level > kLevels) throw std::out_of_range("LevelBalancedReplay: level must be 1..3");
        return static_cast<std::size_t>(level - 1);
    }

    Counts planFrom(std::size_t n, std::size_t cursor) const {
        if (totalSize() < n) throw std::runtime_error("LevelBalancedReplay::sample: not enough transitions");
        Counts want{}, have{}, take{};
        for (std::size_t l = 0; l < kLevels; ++l) { want[l] = n / kLevels; have[l] = buffer(static_cast<int>(l) + 1).size(); }
        for (std::size_t j = 0; j < n % kLevels; ++j) ++want[(cursor + j) % kLevels];     // the remainder rotates
        std::size_t deficit = 0;
        for (std::size_t l = 0; l < kLevels; ++l) { take[l] = std::min(want[l], have[l]); deficit += want[l] - take[l]; }
        // Hand the shortfall to levels with spare transitions, one at a time, in rotating order.
        for (std::size_t round = 0; deficit > 0; ++round) {
            const std::size_t l = (cursor + round) % kLevels;
            if (take[l] < have[l]) { ++take[l]; --deficit; }
        }
        return take;
    }

    std::array<std::unique_ptr<ReplayBuffer>, kLevels> m_buf;
    std::size_t m_cursor = 0;
    std::uint64_t m_batches = 0;
    std::array<std::uint64_t, kLevels> m_drawn{};
};
