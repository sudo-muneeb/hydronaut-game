#pragma once
// ─── Exploration.hpp ──────────────────────────────────────────────────────────
// ε schedules for ε-greedy exploration. Torch-free.
//
//   Episode (legacy baseline): one global ε, multiplied by EPS_DECAY after every episode of
//       any level, floor at the minimum. A level-2 episode (≈ 260 decisions) and a level-1
//       episode (≈ 75 decisions) therefore move ε by the same amount.
//   Decisions: every level has its own ε that falls linearly from `start` to `minimum` over
//       that level's own first H_l training decisions and stays there. One level's episode
//       length cannot change another level's exploration, and ε is a pure function of the
//       decision count, so it is reproducible and easy to log.
//
// Greedy evaluation never uses these: it acts with ε = 0.
#include "RLConfig.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

enum class EpsilonMode { Episode, Decisions };

class EpsilonSchedule {
public:
    EpsilonSchedule() = default;
    EpsilonSchedule(EpsilonMode mode, float start, float minimum, std::array<std::int64_t, 3> horizons)
        : m_mode(mode), m_start(start), m_min(minimum), m_horizon(horizons) {
        if (!(start >= minimum) || minimum < 0.f || start > 1.f) throw std::invalid_argument("EpsilonSchedule: need 1 >= start >= min >= 0");
        for (auto h : horizons) if (h < 1) throw std::invalid_argument("EpsilonSchedule: horizons must be >= 1");
        m_episodeEps = start;
    }

    EpsilonMode mode() const noexcept { return m_mode; }
    float minimum() const noexcept { return m_min; }
    std::int64_t horizon(int level) const { return m_horizon.at(static_cast<std::size_t>(level - 1)); }

    // ε to use for the next decision of `level` after `decisionsOfLevel` decisions of that level.
    float epsilon(int level, std::int64_t decisionsOfLevel) const {
        if (m_mode == EpsilonMode::Episode) return m_episodeEps;
        const double h = static_cast<double>(horizon(level));
        const double frac = std::min(1.0, static_cast<double>(std::max<std::int64_t>(0, decisionsOfLevel)) / h);
        return static_cast<float>(std::max<double>(m_min, m_start + (static_cast<double>(m_min) - m_start) * frac));
    }

    // Call once at the end of every episode (only the Episode mode changes).
    void endEpisode() noexcept {
        if (m_mode == EpsilonMode::Episode) m_episodeEps = std::max(m_min, m_episodeEps * RLConfig::EPS_DECAY);
    }

private:
    EpsilonMode m_mode = EpsilonMode::Decisions;
    float m_start = RLConfig::EPS_START, m_min = RLConfig::EPS_END, m_episodeEps = RLConfig::EPS_START;
    std::array<std::int64_t, 3> m_horizon{RLConfig::EPS_HORIZON_L1, RLConfig::EPS_HORIZON_L2, RLConfig::EPS_HORIZON_L3};
};
