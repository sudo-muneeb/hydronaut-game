#pragma once
// ─── Episode.hpp ──────────────────────────────────────────────────────────────
// Headless episode runner shared by evaluation, benchmarks, diagnostics and tests.
// Torch-free: any IPolicy (random, heuristic, native DQN) can be run.
#include "Policies.hpp"
#include "SemiMdp.hpp"
#include "Simulation.hpp"

#include <array>
#include <cstdint>
#include <vector>

// Seeds are derived from one master seed so every component has its own
// independent stream and (master, level, episode) fully determines a run.
inline std::uint64_t episodeSeed(std::uint64_t master, int level, int episode) {
    return deriveSeed(deriveSeed(master, static_cast<std::uint64_t>(level)), static_cast<std::uint64_t>(episode));
}
inline std::uint64_t envSeedOf(std::uint64_t epSeed)    { return deriveSeed(epSeed, 0); }
inline std::uint64_t holdSeedOf(std::uint64_t epSeed)   { return deriveSeed(epSeed, 1); }
inline std::uint64_t policySeedOf(std::uint64_t epSeed) { return deriveSeed(epSeed, 2); }

struct EpisodeStats {
    double reward      = 0.0;      // undiscounted sum of per-frame rewards
    int    frames      = 0;        // simulated ticks survived
    int    decisions   = 0;        // actions chosen (held actions)
    int    treasures   = 0;
    int    score       = 0;
    bool   terminated  = false;    // died / idle timeout
    bool   truncated   = false;    // reached the time limit alive ("completed")
    EndReason reason   = EndReason::None;
    int    maxThreats  = 0;        // most obstacles in play at once
    std::array<int, kActionCount> actionCounts{};
};

struct EpisodeConfig {
    LevelId level      = LevelId::Level1;
    int     holdMin    = RLConfig::HOLD_MIN;
    int     holdMax    = RLConfig::HOLD_MAX;
    int     maxSteps   = RLConfig::MAX_STEPS;
    bool    idleTimeout = false;   // official gameplay has no idle timeout; opt in explicitly (--idle-timeout)
    // Optional per-tick traces for equivalence tests: Simulation::stateHash() after every tick and
    // the action applied on every tick.
    std::vector<std::uint64_t>* stateTrace  = nullptr;
    std::vector<int>*           actionTrace = nullptr;
};

// Runs one full episode: the policy picks an action, it is held for U[holdMin, holdMax]
// frames (ActionHolder), the simulation is stepped. Fully determined by `epSeed`.
EpisodeStats runEpisode(const MaskLibrary& masks, const EpisodeConfig& cfg, IPolicy& policy, std::uint64_t epSeed);
