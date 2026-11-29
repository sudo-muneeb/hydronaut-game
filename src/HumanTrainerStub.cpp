// ─── HumanTrainerStub.cpp ─────────────────────────────────────────────────────
// Inert "Train on My Play" backend for builds WITHOUT LibTorch
// (CMake -DHYDRONAUT_WITH_TORCH=OFF, and every executable that never trains).
// The real implementation is src/HumanTrainer.cpp. Exactly one of the two is
// linked into an executable.
#include "HumanTrainer.hpp"

// Empty Impl so the defaulted destructor below can instantiate unique_ptr<Impl>.
struct HumanTrainer::Impl {};

bool HumanTrainer::isAvailable() noexcept { return false; }

HumanTrainer& HumanTrainer::instance() {
    static HumanTrainer trainer;
    return trainer;
}

HumanTrainer::HumanTrainer()  = default;
HumanTrainer::~HumanTrainer() = default;

void HumanTrainer::initIfNeeded() {}
void HumanTrainer::shutdown()     {}
void HumanTrainer::saveModel()    {}
void HumanTrainer::recordTransition(const std::vector<float>&, int, float, int, bool, const std::vector<float>&) {}
