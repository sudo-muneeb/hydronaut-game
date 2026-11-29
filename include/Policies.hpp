#pragma once
// ─── Policies.hpp ─────────────────────────────────────────────────────────────
// Controllers that turn an observation into one of the 15 actions. All of them
// are Torch-free; evaluation, playback and tests share them.
#include "Action.hpp"
#include "NativeDQN.hpp"
#include "Rng.hpp"
#include "RLConfig.hpp"

#include <cstdint>

class IPolicy {
public:
    virtual ~IPolicy() = default;
    virtual const char* name() const = 0;
    virtual void reset(std::uint64_t /*episodeSeed*/) {}
    virtual int act(const float* observation) = 0;     // STATE_DIM floats
};

// Uniformly random over all 15 actions (including dash and sonar).
class RandomPolicy final : public IPolicy {
public:
    explicit RandomPolicy(std::uint64_t seed = 0) : m_rng(seed) {}
    const char* name() const override { return "random"; }
    void reset(std::uint64_t seed) override { m_rng.seed(seed ^ 0xA5A5A5A5ULL); }
    int act(const float*) override { return static_cast<int>(m_rng.below(kActionCount)); }
private:
    Rng m_rng;
};

// Hand-written baseline that only reads the observation (schema 2):
//   level 1  : dodge the nearest starfish vertically, otherwise drift to mid-height
//   level 2/3: dodge a close obstacle, otherwise steer toward the treasure
// It never uses dash or sonar.
class HeuristicPolicy final : public IPolicy {
public:
    const char* name() const override { return "heuristic"; }
    int act(const float* observation) override;
};

// Greedy policy of an exported native model (epsilon = 0). The network reads the first
// model.input_dim() entries of the observation: all 56 for a schema-3 model; the first 55,
// which are exactly the schema-2 layout, for the schema-2 baseline model loaded with
// NativeLoadOptions::allowLegacySchema.
class NativePolicy final : public IPolicy {
public:
    explicit NativePolicy(const NativeDQN& model, const char* label = "dqn") : m_model(&model), m_label(label) {}
    const char* name() const override { return m_label; }
    int act(const float* observation) override {
        return NativeDQN::argmax(m_model->q_values(observation, m_model->input_dim()));
    }
private:
    const NativeDQN* m_model;
    const char* m_label;
};
