// ─── test_dqn_math ────────────────────────────────────────────────────────────
// LibTorch build only. Verifies the DQN mathematics against the written formulas and the
// reproducibility / checkpoint-safety guarantees. Runs in a scratch directory.
#include "DQNAgent.hpp"
#include "NativeDQN.hpp"
#include "SemiMdp.hpp"
#include "TestUtil.hpp"

#include <cstdio>
#include <filesystem>
#include <set>
#include <fstream>
#include <sstream>

namespace {
constexpr int D = RLConfig::STATE_DIM;

void fillBatch(Batch& b, int n, std::uint64_t seed, bool allTerminal = false, bool noneTerminal = false) {
    Rng rng(seed);
    b.resize(n);
    for (float& f : b.states) f = rng.uniform01() * 2.f - 1.f;
    for (float& f : b.nextStates) f = rng.uniform01() * 2.f - 1.f;
    for (int i = 0; i < n; ++i) {
        b.actions[i] = rng.below(RLConfig::ACTION_DIM);
        b.returns[i] = (rng.uniform01() - 0.5f) * 20.f;
        b.durations[i] = 1 + static_cast<int>(rng.below(8));
        b.terminated[i] = allTerminal ? 1.f : (noneTerminal ? 0.f : (rng.below(3) == 0 ? 1.f : 0.f));
        b.slots[i] = i;
    }
}

float maxOf(const std::vector<float>& v) { return *std::max_element(v.begin(), v.end()); }

void testTargetsMatchFormula() {
    DQNAgent agent;
    Batch b; fillBatch(b, 96, 1);
    const torch::Tensor y = agent.compute_targets(b).contiguous();
    CHECK(y.size(0) == 96 && y.size(1) == 1);
    int terminal = 0, bootstrapped = 0;
    for (int i = 0; i < 96; ++i) {
        const std::vector<float> next(b.nextStates.begin() + i * D, b.nextStates.begin() + (i + 1) * D);
        const float qmax = maxOf(agent.predict_target_q_values(next));          // max_a Q_target(s_{t+k}, a)
        const float expect = smdpTarget(b.returns[i], b.durations[i], b.terminated[i] != 0.f, qmax);
        CHECK_NEAR(y[i][0].item<float>(), expect, 1e-4 * std::max(1.f, std::abs(expect)));
        (b.terminated[i] != 0.f ? terminal : bootstrapped)++;
    }
    CHECK(terminal > 5 && bootstrapped > 5);
}

void testTerminalNeverBootstrapsAndTruncationDoes() {
    DQNAgent agent;
    Batch bt; fillBatch(bt, 64, 2, /*allTerminal=*/true);
    Batch bn = bt;                                         // identical transitions, but NOT terminal (= truncated)
    std::fill(bn.terminated.begin(), bn.terminated.end(), 0.f);
    const auto yt = agent.compute_targets(bt).contiguous(), yn = agent.compute_targets(bn).contiguous();
    for (int i = 0; i < 64; ++i) {
        CHECK(yt[i][0].item<float>() == bt.returns[i]);                       // terminal: Y == R exactly, whatever Q(s') is
        const std::vector<float> next(bt.nextStates.begin() + i * D, bt.nextStates.begin() + (i + 1) * D);
        const float expectGap = bootstrapDiscount(RLConfig::GAMMA, bt.durations[i]) * maxOf(agent.predict_target_q_values(next));
        CHECK_NEAR(yn[i][0].item<float>() - yt[i][0].item<float>(), expectGap, 1e-4 * std::max(1.f, std::abs(expectGap)));
    }
    // an enormous next-state value must not leak into a terminal target
    Batch big = bt;
    for (float& f : big.nextStates) f = 1e6f;
    const auto yb = agent.compute_targets(big).contiguous();
    for (int i = 0; i < 64; ++i) CHECK(yb[i][0].item<float>() == big.returns[i]);
}

void testDiscountDependsOnDuration() {
    DQNAgent agent;
    Batch a; fillBatch(a, 8, 3, false, true);
    Batch b = a;
    for (int i = 0; i < 8; ++i) { a.durations[i] = 1; b.durations[i] = 8; }
    const auto ya = agent.compute_targets(a).contiguous(), yb = agent.compute_targets(b).contiguous();
    for (int i = 0; i < 8; ++i) {
        const std::vector<float> next(a.nextStates.begin() + i * D, a.nextStates.begin() + (i + 1) * D);
        const float q = maxOf(agent.predict_target_q_values(next));
        CHECK_NEAR(ya[i][0].item<float>() - a.returns[i], RLConfig::GAMMA * q, 1e-4 * std::max(1.f, std::abs(q)));
        CHECK_NEAR(yb[i][0].item<float>() - b.returns[i], std::pow(RLConfig::GAMMA, 8) * q, 1e-4 * std::max(1.f, std::abs(q)));
    }
}

void testLearnStatsAndDescent() {
    torch::set_num_threads(1);
    DQNAgent agent;
    Batch b; fillBatch(b, 64, 4);
    float first = 0.f, last = 0.f;
    for (int i = 0; i < 300; ++i) {
        const LearnStats s = agent.learn(b);
        if (i == 0) {
            first = s.loss;
            CHECK(s.gradNorm > 0.f && std::isfinite(s.gradNorm));
            CHECK(s.maxAbsTd >= s.meanAbsTd && s.maxAbsTarget >= std::abs(s.meanTarget) - 1e-4f);
            double dur = 0, term = 0;
            for (int k = 0; k < 64; ++k) { dur += b.durations[k]; term += b.terminated[k]; }
            CHECK_NEAR(s.meanDuration, dur / 64.0, 1e-5);
            CHECK_NEAR(s.terminalFraction, term / 64.0, 1e-6);
        }
        CHECK(std::isfinite(s.loss) && std::isfinite(s.meanQ));
        last = s.loss;
    }
    CHECK_MSG(last < first * 0.25f, "loss must fall when fitting a fixed batch");
}

// Chain A --(R=1, k=3)--> B --(R=10, k=2, terminal). True values: Q(B,0) = 10, Q(A,0) = 1 + gamma^3 * 10.
void testConvergesToKnownValues() {
    torch::set_num_threads(1);
    DQNAgent::Options o; o.seed = 11;
    DQNAgent agent(o);
    std::vector<float> A(D, 0.f), B(D, 0.f);
    A[3] = 0.3f; A[4] = 0.7f; B[3] = 0.9f; B[4] = 0.1f;
    Batch b; b.resize(2);
    std::copy(A.begin(), A.end(), b.states.begin());            std::copy(B.begin(), B.end(), b.nextStates.begin());       // A -> B
    std::copy(B.begin(), B.end(), b.states.begin() + D);        std::copy(A.begin(), A.end(), b.nextStates.begin() + D);   // B -> (terminal)
    b.actions = {0, 0};
    b.returns = {1.f, 10.f};
    b.durations = {3, 2};
    b.terminated = {0.f, 1.f};
    for (int i = 0; i < 6000; ++i) agent.learn(b);
    const float qB = agent.predict_q_values(B)[0], qA = agent.predict_q_values(A)[0];
    const float expectA = 1.f + bootstrapDiscount(RLConfig::GAMMA, 3) * 10.f;
    std::cout << "  Q(B,0) = " << qB << " (true 10), Q(A,0) = " << qA << " (true " << expectA << ")\n";
    CHECK_NEAR(qB, 10.0, 0.3);
    CHECK_NEAR(qA, expectA, 0.5);
}

void testSeedingReproducibility() {
    torch::set_num_threads(1);
    DQNAgent::Options o1; o1.seed = 5;
    DQNAgent::Options o2; o2.seed = 6;
    DQNAgent a(o1), b(o1), c(o2);
    auto same = [](const NativeDQN::Parameters& x, const NativeDQN::Parameters& y) {
        return x.w1 == y.w1 && x.b1 == y.b1 && x.w2 == y.w2 && x.b2 == y.b2 && x.w3 == y.w3 && x.b3 == y.b3; };
    CHECK(same(a.native_parameters(), b.native_parameters()));          // LibTorch init is seeded
    CHECK(!same(a.native_parameters(), c.native_parameters()));
    // exploration stream
    std::vector<float> s(D, 0.2f);
    std::vector<int> acts_a, acts_b;
    a.setEpsilon(0.7f); b.setEpsilon(0.7f);
    for (int i = 0; i < 200; ++i) { acts_a.push_back(a.choose_action(s)); acts_b.push_back(b.choose_action(s)); }
    CHECK(acts_a == acts_b);
    // identical training from identical seeds gives bit-identical weights
    ReplayBuffer r1(500, 9), r2(500, 9);
    Rng gen(1);
    std::vector<float> st(D), nx(D);
    for (int i = 0; i < 500; ++i) {
        for (auto& f : st) f = gen.uniform01(); for (auto& f : nx) f = gen.uniform01();
        r1.push(st.data(), i % 15, gen.uniform01(), 1 + i % 8, i % 11 == 0, nx.data());
        r2.push(st.data(), i % 15, r1.returnAt(i), 1 + i % 8, i % 11 == 0, nx.data());
    }
    DQNAgent t1(o1), t2(o1);
    Batch ba, bb;
    for (int i = 0; i < 60; ++i) { r1.sample(64, ba); r2.sample(64, bb); CHECK(ba.slots == bb.slots); t1.learn(ba); t2.learn(bb); }
    CHECK(same(t1.native_parameters(), t2.native_parameters()));
}

void testCheckpointSchemaProtection() {
    namespace fs = std::filesystem;
    if (fs::exists("CMakeLists.txt") || fs::exists("assets")) { std::cerr << "refusing to run in a project directory\n"; CHECK(false); return; }
    DQNAgent agent;                                   // schema 3, 56 inputs
    DQNAgent::Options lo1; lo1.schema = 1; DQNAgent::Options lo2; lo2.schema = 2;
    for (const char* f : {"cur.pt", "leg.pt", "s2.pt", "cur.bin", "leg.bin", "s2.bin"}) fs::remove(f);
    agent.save_model("cur.pt");
    CHECK(DQNAgent::checkpoint_schema("cur.pt") == 3);
    CHECK(DQNAgent::checkpoint_schema("does_not_exist.pt") == -1);
    { std::ofstream f("junk.pt"); f << "garbage"; }
    CHECK(DQNAgent::checkpoint_schema("junk.pt") == -1);
    { DQNAgent other; other.load_model("cur.pt"); CHECK(other.native_parameters().w1 == agent.native_parameters().w1); }

    // A checkpoint written by the ORIGINAL code: plain torch::save of the module (55 inputs), no schema key.
    {
        DQNNet net(RLConfig::STATE_DIM_SCHEMA2, RLConfig::HIDDEN_DIM, RLConfig::ACTION_DIM);
        torch::save(net, "leg.pt");
    }
    CHECK(DQNAgent::checkpoint_schema("leg.pt") == 1);
    std::string msg;
    { DQNAgent x; CHECK(throwsAs<std::runtime_error>([&] { x.load_model("leg.pt"); }, &msg)); CHECK(msg.find("state schema 1") != std::string::npos); }
    // even with the legacy flag a current-schema (56-input) agent cannot hold 55-input weights
    { DQNAgent x; CHECK(throwsAs<std::runtime_error>([&] { x.load_model("leg.pt", true); }, &msg)); CHECK(msg.find("55 inputs") != std::string::npos); }
    { DQNAgent x(lo1); CHECK(throwsAs<std::runtime_error>([&] { x.load_model("leg.pt"); }) == false);   // an agent built for schema 1 reads it
      CHECK(x.inputDim() == 55); }
    { DQNAgent x(lo1); x.load_model("leg.pt", /*allowLegacySchema=*/true); }

    // A schema-2 checkpoint (the previous 55-feature layout) is just as foreign to a schema-3 agent.
    { DQNAgent s2(lo2); s2.save_model("s2.pt"); CHECK(DQNAgent::checkpoint_schema("s2.pt") == 2);
      DQNAgent x; CHECK(throwsAs<std::runtime_error>([&] { x.load_model("s2.pt"); }, &msg)); CHECK(msg.find("state schema 2") != std::string::npos);
      CHECK(throwsAs<std::runtime_error>([&] { x.load_model("s2.pt", true); }));            // flag alone is not enough (shape differs)
      DQNAgent y(lo2); y.load_model("s2.pt"); CHECK(y.native_parameters().w1 == s2.native_parameters().w1); }

    // The legacy file is never overwritten, by training-side saves or by exports.
    std::ifstream f0("leg.pt", std::ios::binary); std::stringstream before; before << f0.rdbuf(); f0.close();
    CHECK(throwsAs<std::runtime_error>([&] { agent.save_model("leg.pt"); }, &msg));
    CHECK(msg.find("refusing to overwrite") != std::string::npos);
    std::ifstream f1("leg.pt", std::ios::binary); std::stringstream after; after << f1.rdbuf();
    CHECK(before.str() == after.str());

    // Protected baseline names can never be written, whatever their content or schema.
    CHECK(RLConfig::isProtectedModelName("hydronaut_dqn_v2.pt") && RLConfig::isProtectedModelName("/x/y/hydronaut_dqn_v2.bin"));
    CHECK(RLConfig::isProtectedModelName("hydronaut_dqn.pt") && RLConfig::isProtectedModelName("hydronaut_dqn.bin"));
    CHECK(!RLConfig::isProtectedModelName("hydronaut_dqn_v3.pt") && !RLConfig::isProtectedModelName("hydronaut_dqn_v2.pt.new"));
    CHECK(throwsAs<std::runtime_error>([&] { agent.save_model("hydronaut_dqn_v2.pt"); }, &msg) && msg.find("protected") != std::string::npos);
    CHECK(throwsAs<std::runtime_error>([&] { agent.export_native_model("hydronaut_dqn_v2.bin"); }, &msg) && msg.find("protected") != std::string::npos);
    CHECK(!fs::exists("hydronaut_dqn_v2.pt") && !fs::exists("hydronaut_dqn_v2.bin"));

    agent.export_native_model("cur.bin");
    CHECK(NativeDQN::peek_state_schema("cur.bin") == 3);
    DQNAgent legacyAgent(lo1);
    legacyAgent.export_native_model("leg.bin");                      // a schema-1 agent writes a schema-1 tag
    CHECK(NativeDQN::peek_state_schema("leg.bin") == 1);
    CHECK(throwsAs<std::runtime_error>([&] { agent.export_native_model("leg.bin"); }));            // 3 over 1: refused
    CHECK(throwsAs<std::runtime_error>([&] { legacyAgent.export_native_model("cur.bin"); }));       // 1 over 3: refused
    CHECK(throwsAs<std::runtime_error>([&] { agent.export_native_model("cur.bin", 1); }));          // 56 inputs cannot carry a schema-1 tag
    { NativeDQN n; n.load_model("cur.bin"); CHECK(n.state_schema() == 3 && n.input_dim() == 56); }
    CHECK(throwsAs<NativeModelError>([] { NativeDQN n; n.load_model("leg.bin"); }));
    { NativeDQN n; NativeLoadOptions lo; lo.allowLegacySchema = true; n.load_model("leg.bin", lo); CHECK(n.state_schema() == 1 && n.input_dim() == 55); }
}

// A schema-2 agent has 55 inputs and reads the first 55 entries of the (56-wide) stored observations.
void testSchema2AgentReadsPrefix() {
    DQNAgent::Options lo2; lo2.schema = 2; lo2.seed = 3;
    DQNAgent a(lo2);
    CHECK(a.inputDim() == 55 && a.schema() == 2);
    std::vector<float> full(D), prefix;
    Rng rng(9);
    for (float& f : full) f = rng.uniform01() * 2.f - 1.f;
    prefix.assign(full.begin(), full.begin() + 55);
    const auto qa = a.predict_q_values(full), qb = a.predict_q_values(prefix);
    CHECK(qa == qb);                                              // the 56th feature is ignored
    CHECK(a.greedy_action(full.data()) == a.greedy_action(prefix.data()));
    full[55] = -7.f;                                              // changing it cannot change anything
    CHECK(a.predict_q_values(full) == qa);
    // and the schema-3 agent does use it
    DQNAgent b; auto q1 = b.predict_q_values(full); full[55] = 0.5f; CHECK(b.predict_q_values(full) != q1);
    // training a 55-input agent on 56-wide batches works and never touches column 56
    Batch bt; fillBatch(bt, 64, 12);
    for (int i = 0; i < 20; ++i) { const LearnStats st = a.learn(bt); CHECK(std::isfinite(st.loss)); }
    const NativeDQN::Parameters p = a.native_parameters();
    CHECK(p.inputDim == 55 && p.w1.size() == 128u * 55u);
    NativeDQN n; n.set_parameters(p, 2);
    const auto nq = n.q_values(prefix);
    const auto tq = a.predict_q_values(prefix);
    for (int k = 0; k < RLConfig::ACTION_DIM; ++k) CHECK_NEAR(nq[k], tq[k], 1e-3);
}

// Per-level diagnostics: counts, means and the per-level gradient norms.
void testPerLevelDiagnostics() {
    torch::set_num_threads(1);
    DQNAgent agent;
    Batch b; fillBatch(b, 60, 21);
    for (int i = 0; i < 60; ++i) { b.levels[i] = static_cast<std::uint8_t>(1 + i % 3); }
    LearnDiag diag; diag.perLevelGrad = true;
    const LearnStats st = agent.learn(b, &diag);
    CHECK(st.level[0].n == 20 && st.level[1].n == 20 && st.level[2].n == 20);
    CHECK(diag.q.size() == 60 && diag.target.size() == 60);
    double meanAbs = 0; for (int i = 0; i < 60; ++i) meanAbs += std::abs(diag.target[i] - diag.q[i]) / 60.0;
    CHECK_NEAR(st.meanAbsTd, meanAbs, 1e-4);
    double mseAll = 0; for (int l = 0; l < 3; ++l) mseAll += st.level[l].mse * st.level[l].n / 60.0;
    CHECK_NEAR(st.loss, mseAll, 1e-3 * std::max(1.0, mseAll));               // the batch loss is the sample-weighted level mean
    for (int l = 0; l < 3; ++l) CHECK(std::isfinite(diag.levelGradNorm[l]) && diag.levelGradNorm[l] > 0.f);
    CHECK(st.gradNormClipped <= RLConfig::GRAD_CLIP + 1e-4f && st.gradNormClipped <= st.gradNorm + 1e-4f);
    // a single-level batch: that level's own gradient is the whole gradient; absent levels are NaN
    Batch one; fillBatch(one, 32, 22);
    for (int i = 0; i < 32; ++i) one.levels[i] = 2;
    DQNAgent fresh; LearnDiag d2; d2.perLevelGrad = true;
    const LearnStats s2 = fresh.learn(one, &d2);
    CHECK(std::isnan(d2.levelGradNorm[0]) && std::isnan(d2.levelGradNorm[2]));
    CHECK_NEAR(d2.levelGradNorm[1], s2.gradNorm, 1e-3 * std::max(1.f, s2.gradNorm));
    // diagnostics must not change the learning itself
    DQNAgent x, y; Batch c; fillBatch(c, 64, 23);
    LearnDiag dd; dd.perLevelGrad = true;
    x.learn(c, &dd); y.learn(c);
    const auto px = x.native_parameters(), py = y.native_parameters();
    CHECK(px.w1 == py.w1 && px.w3 == py.w3);
}

// An externally owned exploration stream and epsilon: reproducible, and epsilon 0 is purely greedy.
void testExplicitExplorationStream() {
    DQNAgent a, b;
    std::vector<float> s(D, 0.3f);
    Rng r1(5), r2(5), r3(6);
    int same = 0, diff = 0;
    for (int i = 0; i < 300; ++i) { const int x = a.choose_action(s.data(), 0.6f, r1), y = b.choose_action(s.data(), 0.6f, r2), z = a.choose_action(s.data(), 0.6f, r3); same += x == y; diff += x != z; }
    CHECK(same == 300 && diff > 20);
    for (int i = 0; i < 100; ++i) CHECK(a.choose_action(s.data(), 0.f, r1) == a.greedy_action(s.data()));   // epsilon 0 = greedy
    std::set<int> seen; for (int i = 0; i < 400; ++i) seen.insert(a.choose_action(s.data(), 1.f, r1));
    CHECK(seen.size() >= 12);                                                                             // epsilon 1 explores everything
}

void testNativeAgreesWithTorch() {
    std::filesystem::remove("agree.bin");           // the scratch directory persists between runs
    DQNAgent agent;
    agent.export_native_model("agree.bin");
    NativeDQN n; n.load_model("agree.bin");
    Rng rng(4);
    int mism = 0;
    for (int i = 0; i < 500; ++i) {
        std::vector<float> s(D);
        for (float& f : s) f = rng.uniform01() * 2.f - 1.f;
        const auto tq = agent.predict_q_values(s);
        const auto nq = n.q_values(s);
        for (int a = 0; a < RLConfig::ACTION_DIM; ++a) CHECK_NEAR(tq[a], nq[a], 1e-4);
        if (static_cast<int>(std::max_element(tq.begin(), tq.end()) - tq.begin()) != n.choose_action(s)) ++mism;
        CHECK(agent.greedy_action(s.data()) == static_cast<int>(std::max_element(tq.begin(), tq.end()) - tq.begin()));
    }
    CHECK(mism == 0);
}
}  // namespace

int main() {
    torch::set_num_threads(1);
    return runTests({
        {"targets match R + gamma^k max Q' (terminal-aware)", testTargetsMatchFormula},
        {"terminal never bootstraps, truncation does",        testTerminalNeverBootstrapsAndTruncationDoes},
        {"discount depends on the held duration k",           testDiscountDependsOnDuration},
        {"learn(): stats + loss descent",                     testLearnStatsAndDescent},
        {"converges to analytically known values",            testConvergesToKnownValues},
        {"seeded init, exploration and training",             testSeedingReproducibility},
        {"checkpoint schema protection",                      testCheckpointSchemaProtection},
        {"schema-2 agent reads the first 55 features",        testSchema2AgentReadsPrefix},
        {"per-level learn diagnostics + gradient norms",      testPerLevelDiagnostics},
        {"explicit exploration stream and epsilon",           testExplicitExplorationStream},
        {"native engine agrees with LibTorch",                testNativeAgreesWithTorch},
    });
}
