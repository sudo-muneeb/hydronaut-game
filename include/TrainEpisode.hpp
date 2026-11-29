#pragma once
// ─── TrainEpisode.hpp ─────────────────────────────────────────────────────────
// One training episode, shared by train_hydronaut and the tests. Torch-free.
//
// It is the training-side twin of runEpisode(): the same Simulation, the same ActionHolder
// protocol (decide, hold k frames, decide again), the same seeds (envSeedOf / holdSeedOf of the
// episode seed). With the identity RewardTransform, the same policy and the same episode seed it
// therefore produces exactly the trajectory runEpisode() produces (tests/test_execution_paths.cpp
// compares the per-tick state hashes).
//
// What differs is only what is STORED for learning, never what the environment does:
//
//   stored per-frame reward = scale[level] * ( r_env + F ),
//   F = beta * ( D(s) - gamma * D(s') )   on level 1 when beta > 0, else 0,
//
// where D in [0,1] is Simulation::dangerLevel() and Phi(s) = -beta * D(s) is a bounded state
// potential, so F = gamma * Phi(s') - Phi(s) is textbook potential-based shaping (Ng, Harada &
// Russell 1999) with the PER-FRAME discount gamma of the semi-MDP return. The terminal state has
// Phi = 0 (a collision), a time-limit truncation keeps Phi(s') because that state is not terminal.
// Over any hold of k frames the shaping terms telescope to gamma^k Phi(s_k) - Phi(s_0), so the
// semi-MDP return R = sum gamma^i r_i and target R + gamma^k max Q(s') stay consistent, and
// |sum of F| is bounded by beta no matter how long the episode is.
// The raw environment reward is what is reported and evaluated; `scale` is a positive constant per
// level (changes the optimisation balance of the shared network, not the ordering of rewards).
#include "ReplayBuffer.hpp"
#include "SemiMdp.hpp"
#include "Simulation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

struct RewardTransform {
    std::array<float, 3> scale{1.f, 1.f, 1.f};   // per level, > 0
    float dangerBeta = 0.f;                       // level-1 danger shaping weight (0 = original reward)
    float gamma = RLConfig::GAMMA;
};

struct TrainEpisodeResult {
    double rawReward = 0;          // sum of environment rewards (what evaluation reports)
    double shapingSum = 0;         // sum of F over the episode (telescopes; |.| <= beta)
    double storedReturnSum = 0;    // sum of the stored per-frame rewards
    float  maxAbsShaping = 0.f;    // largest |F| of one frame
    int    frames = 0, decisions = 0, treasures = 0, score = 0;
    bool   terminated = false, truncated = false;
    EndReason reason = EndReason::None;
    std::array<int, kActionCount> actionCounts{};
};

// choose(const float* obs) -> action, called exactly when a new action is needed (the recorder is
//   begun with it right after).
// afterFrame(const StepResult&) is called after every simulated frame, once the transition (if the
//   hold ended) has been stored; the trainer does its gradient step there.
template <class Choose, class AfterFrame>
TrainEpisodeResult runTrainingEpisode(Simulation& sim, ActionHolder& holder, HoldRecorder& recorder,
                                      std::uint64_t epSeed, const RewardTransform& rt,
                                      Choose&& choose, AfterFrame&& afterFrame,
                                      std::vector<std::uint64_t>* stateTrace = nullptr,
                                      std::vector<int>* actionTrace = nullptr) {
    TrainEpisodeResult res;
    const std::size_t levelIdx = static_cast<std::size_t>(static_cast<int>(sim.level()) - 1);
    const float scale = rt.scale[levelIdx];
    const bool shape = rt.dangerBeta > 0.f && sim.level() == LevelId::Level1;

    std::vector<float> obs(RLConfig::STATE_DIM), next(RLConfig::STATE_DIM);
    sim.reset(envSeedOf(epSeed));
    sim.observe(obs.data());
    holder.reseed(holdSeedOf(epSeed));
    float danger = shape ? sim.dangerLevel() : 0.f;
    int action = kActionIdle;
    StepResult r;
    for (;;) {
        if (recorder.needsDecision()) {
            action = choose(obs.data());
            recorder.begin(obs.data(), action);
            ++res.decisions;
            ++res.actionCounts[static_cast<std::size_t>(action)];
        }
        r = sim.step(action);
        sim.observe(next.data());
        if (stateTrace)  stateTrace->push_back(sim.stateHash());
        if (actionTrace) actionTrace->push_back(action);
        res.rawReward += r.reward;
        ++res.frames;
        float stored = r.reward;
        if (shape) {
            const float dangerNext = r.terminated ? 0.f : sim.dangerLevel();      // Phi(terminal) = 0
            const float f = rt.dangerBeta * (danger - rt.gamma * dangerNext);     // gamma*Phi(s') - Phi(s), Phi = -beta*D
            res.shapingSum += f;
            res.maxAbsShaping = std::max(res.maxAbsShaping, std::abs(f));
            stored += f;
            danger = dangerNext;
        }
        stored *= scale;
        res.storedReturnSum += stored;
        // Stores the transition when the hold ends or the episode ends (even mid-hold).
        recorder.onFrame(stored, next.data(), r.terminated, r.truncated);
        obs.swap(next);
        afterFrame(r);
        if (r.done()) break;
    }
    res.terminated = r.terminated;
    res.truncated = r.truncated;
    res.reason = r.reason;
    res.treasures = sim.treasuresCollected();
    res.score = sim.score();
    return res;
}
