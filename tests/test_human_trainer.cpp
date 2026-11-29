// test_human_trainer — "Train on My Play" backend (LibTorch build only).
// Feeds synthetic human-play transitions to HumanTrainer and verifies that it really trains
// and persists: the checkpoint (state schema 3) is written, the framework-free model is
// exported alongside it, and the two hold identical weights. A checkpoint of another schema
// at the target path must be left untouched, and nothing may be saved over it.
// Must run in a scratch directory (CTest WORKING_DIRECTORY): it writes both files.
#include "DQNAgent.hpp"
#include "HumanTrainer.hpp"
#include "NativeDQN.hpp"
#include "RLConfig.hpp"
#include "TestUtil.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>

int main() {
    namespace fs = std::filesystem;
    CHECK(HumanTrainer::isAvailable());
    if (fs::exists("CMakeLists.txt") || fs::exists("assets")) {
        std::cerr << "refusing to run in a project directory (would overwrite a real model)\n";
        return 2;
    }
    fs::remove(RLConfig::MODEL_PATH); fs::remove(RLConfig::NATIVE_MODEL_PATH);

    // Part 1: a schema-1 checkpoint sits where the trainer wants to write. It must survive.
    {
        DQNNet net(RLConfig::STATE_DIM_SCHEMA2, RLConfig::HIDDEN_DIM, RLConfig::ACTION_DIM);
        torch::save(net, RLConfig::MODEL_PATH);          // original format: no schema key
    }
    auto slurp = [](const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); };
    const std::string legacyBytes = slurp(RLConfig::MODEL_PATH);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    auto state = [&] { std::vector<float> s(RLConfig::STATE_DIM); for (float& f : s) f = u(rng); return s; };
    {
        auto& t = HumanTrainer::instance();
        for (int i = 0; i < 300; ++i) t.recordTransition(state(), i % 15, u(rng), 1 + i % 8, i % 100 == 99, state());
        t.shutdown();
    }
    CHECK(slurp(RLConfig::MODEL_PATH) == legacyBytes);                  // untouched
    CHECK(!fs::exists(RLConfig::NATIVE_MODEL_PATH));                    // nothing exported either
    fs::remove(RLConfig::MODEL_PATH);

    // Part 2: normal operation from scratch.
    auto& t = HumanTrainer::instance();
    t.recordTransition(state(), 99, 0.f, 1, false, state());            // invalid action: ignored
    t.recordTransition(state(), 3, 0.f, 0, false, state());             // invalid duration: ignored
    t.recordTransition(std::vector<float>(5), 3, 0.f, 1, false, state());   // wrong size: ignored
    for (int i = 0; i < 1500; ++i)
        t.recordTransition(state(), i % 15, u(rng) - 0.5f, 1 + i % 8, i % 500 == 499, state());
    t.shutdown();

    CHECK(fs::exists(RLConfig::MODEL_PATH));
    CHECK(fs::exists(RLConfig::NATIVE_MODEL_PATH));
    if (testutil::g_failures == 0) {
        CHECK(DQNAgent::checkpoint_schema(RLConfig::MODEL_PATH) == static_cast<int>(RLConfig::STATE_SCHEMA_VERSION));
        DQNAgent a; a.load_model(RLConfig::MODEL_PATH);
        NativeDQN n; n.load_model(RLConfig::NATIVE_MODEL_PATH);
        CHECK(n.state_schema() == RLConfig::STATE_SCHEMA_VERSION);
        const auto p = a.native_parameters(), q = n.parameters();
        CHECK(p.w1 == q.w1 && p.b1 == q.b1 && p.w2 == q.w2 && p.b2 == q.b2 && p.w3 == q.w3 && p.b3 == q.b3);
    }
    std::cout << (testutil::g_failures ? "FAILED\n" : "HumanTrainer: trained, saved schema-3 .pt and exported .bin; foreign checkpoint untouched OK\n");
    return testutil::g_failures ? 1 : 0;
}
