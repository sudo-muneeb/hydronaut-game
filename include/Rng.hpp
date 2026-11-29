#pragma once
// ─── Rng.hpp ──────────────────────────────────────────────────────────────────
// Small, copyable, platform-independent random number generator (PCG32).
//
// Why not std::mt19937 + std::uniform_*_distribution? The standard does not
// specify the distribution algorithms, so the same seed gives different numbers
// with different standard libraries. Everything here is fully specified, so a
// seed reproduces the same environment, exploration and replay samples on any
// platform. Nothing in the simulation or training code uses std::rand().
#include <cstdint>

// SplitMix64 step (used for seeding and for deriving independent sub-seeds).
inline std::uint64_t splitmix64(std::uint64_t& x) noexcept {
    std::uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Derives an independent seed for sub-stream `stream` from a master seed.
inline std::uint64_t deriveSeed(std::uint64_t master, std::uint64_t stream) noexcept {
    std::uint64_t x = master ^ (stream * 0xD1B54A32D192ED03ULL);
    splitmix64(x);
    return splitmix64(x);
}

class Rng {
public:
    explicit Rng(std::uint64_t seedValue = 0) noexcept { seed(seedValue); }

    void seed(std::uint64_t seedValue) noexcept {
        std::uint64_t x = seedValue;
        const std::uint64_t initState = splitmix64(x);
        const std::uint64_t initSeq   = splitmix64(x);
        m_state = 0u;
        m_inc   = (initSeq << 1u) | 1u;
        next();
        m_state += initState;
        next();
    }

    // Uniform 32-bit value.
    std::uint32_t next() noexcept {
        const std::uint64_t old = m_state;
        m_state = old * 6364136223846793005ULL + m_inc;
        const std::uint32_t xorshifted = static_cast<std::uint32_t>(((old >> 18u) ^ old) >> 27u);
        const std::uint32_t rot        = static_cast<std::uint32_t>(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-static_cast<std::int32_t>(rot)) & 31));
    }

    // Unbiased uniform integer in [0, n)  (Lemire's method with rejection). n > 0.
    std::uint32_t below(std::uint32_t n) noexcept {
        std::uint64_t m = static_cast<std::uint64_t>(next()) * n;
        std::uint32_t l = static_cast<std::uint32_t>(m);
        if (l < n) {
            const std::uint32_t t = (0u - n) % n;
            while (l < t) {
                m = static_cast<std::uint64_t>(next()) * n;
                l = static_cast<std::uint32_t>(m);
            }
        }
        return static_cast<std::uint32_t>(m >> 32);
    }

    // Uniform integer in [lo, hi] (inclusive).
    int range(int lo, int hi) noexcept {
        return lo + static_cast<int>(below(static_cast<std::uint32_t>(hi - lo + 1)));
    }

    // Uniform float in [0, 1) with 24 random bits.
    float uniform01() noexcept {
        return static_cast<float>(next() >> 8) * (1.0f / 16777216.0f);
    }

    std::uint64_t stateWord() const noexcept { return m_state ^ (m_inc * 0x9E3779B97F4A7C15ULL); }

private:
    std::uint64_t m_state = 0;
    std::uint64_t m_inc   = 1;
};
