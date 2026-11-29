#pragma once
#include <memory>
#include <vector>

// "Train on My Play" backend. Two interchangeable implementations share this
// header (and an identical class layout) and are chosen at link time:
//   • src/HumanTrainer.cpp      — LibTorch-backed (CMake HYDRONAUT_WITH_TORCH=ON)
//   • src/HumanTrainerStub.cpp  — inert, no LibTorch (HYDRONAUT_WITH_TORCH=OFF)
// This header therefore never mentions LibTorch types.
//
// It learns from the human's held actions as semi-Markov transitions (see SemiMdp.hpp).
// It reads and writes only RLConfig::MODEL_PATH / NATIVE_MODEL_PATH (state schema 2) and
// never touches a checkpoint of another schema.
class HumanTrainer {
public:
    static HumanTrainer& instance();

    // True when this build can train from human play (LibTorch backend). The menu
    // uses this to disable the option in lightweight builds.
    static bool isAvailable() noexcept;

    // One held action: `frames` consecutive ticks of `action` starting in `state`,
    // `discountedReturn` = sum gamma^i r_i, `next` = observation after the last tick.
    void recordTransition(const std::vector<float>& state, int action, float discountedReturn,
                          int frames, bool terminated, const std::vector<float>& next);

    void saveModel();     // force-save the current network
    void shutdown();      // save and release LibTorch state before exit

private:
    HumanTrainer();
    ~HumanTrainer();
    void initIfNeeded();

    struct Impl;                    // DQNAgent + ReplayBuffer (LibTorch build only)
    std::unique_ptr<Impl> m_impl;

    bool m_initialized = false;
    long m_frames      = 0;
    long m_lastLearn   = 0;
};
