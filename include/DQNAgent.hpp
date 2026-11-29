#pragma once
// ─── DQNAgent.hpp ────────────────────────────────────────────────────────────
// Header-only DQN agent on LibTorch (development/training builds only).
//
// Network:  Linear(56→128) → ReLU → Linear(128→128) → ReLU → Linear(128→15)
//           (schema 3; an agent built with Options::schema = 2 has 55 inputs and reads the first
//           55 entries of every observation - the schema-2 layout - so the old baseline can be
//           trained and evaluated bit-for-bit.)
//
// Learning target for a transition that held an action for k frames
// (see SemiMdp.hpp):
//     Y = R + (1 - terminated) * gamma^k * max_a Q_target(s_{t+k}, a)
// with R = sum_{i<k} gamma^i r_{t+i} and gamma per FRAME. Truncated episodes are
// NOT terminated and bootstrap from their stored final observation.
//
// Reproducibility: the constructor seeds LibTorch's global generator before the
// weights are initialised and seeds the ε-greedy stream separately. Use one
// intra-op thread (torch::set_num_threads(1), done by train_hydronaut) for
// bit-for-bit repeatable training.
#include <torch/torch.h>

#include "NativeDQN.hpp"
#include "ReplayBuffer.hpp"
#include "RLConfig.hpp"
#include "Rng.hpp"
#include "SemiMdp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// ─── Neural network ──────────────────────────────────────────────────────────
struct DQNNetImpl : torch::nn::Module {
    torch::nn::Linear fc1{nullptr}, fc2{nullptr}, fc3{nullptr};

    DQNNetImpl(int inputDim, int hiddenDim, int outputDim) : torch::nn::Module("DQNNet") {
        fc1 = register_module("fc1", torch::nn::Linear(inputDim,  hiddenDim));
        fc2 = register_module("fc2", torch::nn::Linear(hiddenDim, hiddenDim));
        fc3 = register_module("fc3", torch::nn::Linear(hiddenDim, outputDim));
    }
    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(fc1->forward(x));
        x = torch::relu(fc2->forward(x));
        return fc3->forward(x);          // raw Q-values
    }
};
TORCH_MODULE(DQNNet);

enum class LossKind { Mse, Huber };

// Diagnostics of one gradient update.
struct LearnStats {
    float loss = 0.f;
    float meanQ = 0.f, maxAbsQ = 0.f;           // online Q(s,a) of the taken actions
    float meanTarget = 0.f, maxAbsTarget = 0.f; // semi-MDP targets Y
    float meanAbsTd = 0.f, maxAbsTd = 0.f;      // |Y - Q(s,a)|
    float gradNorm = 0.f;                       // global L2 norm BEFORE clipping
    float gradNormClipped = 0.f;                // global L2 norm of the gradient actually applied (after clipping)
    float meanDuration = 0.f;                   // mean k in the batch
    float terminalFraction = 0.f;
    // The same quantities for the samples of each level (index 0 = level 1). Levels are read from
    // Batch::levels; n == 0 means the level is absent from the batch.
    struct PerLevel {
        int   n = 0;
        float meanQ = 0.f, meanTarget = 0.f, meanReturn = 0.f, meanAbsTd = 0.f, maxAbsTd = 0.f;
        float mse = 0.f;                        // mean (Y - Q)^2 over this level's samples
    };
    std::array<PerLevel, 3> level{};
};

// Optional extra output of learn() for diagnostics.
struct LearnDiag {
    bool perLevelGrad = false;                  // in: also compute the gradient norm of each level's own loss (3 extra backward passes)
    std::vector<float> q, target;               // out: Q(s,a) and Y of every sample, batch order
    std::array<float, 3> levelGradNorm{};       // out: pre-clip global norm of grad(mean MSE of that level's samples); NaN if absent
};

// ─── DQN Agent ───────────────────────────────────────────────────────────────
class DQNAgent {
public:
    struct Options {
        std::uint64_t seed = RLConfig::RANDOM_SEED;
        LossKind      loss = LossKind::Mse;
        unsigned      schema = RLConfig::STATE_SCHEMA_VERSION;   // 3 = current (56 inputs); 1/2 = legacy 55-input network
        float         gradClip = RLConfig::GRAD_CLIP;
        float         lr = RLConfig::LR;           // Adam learning rate
        bool          doubleDqn = false;           // Y = R + gamma^k Q_target(s', argmax_a Q_online(s', a)) (van Hasselt 2016)
    };

    DQNAgent() : DQNAgent(Options{}) {}
    explicit DQNAgent(const Options& opt)
        : m_schema(opt.schema)
        , m_inputDim(opt.schema == RLConfig::STATE_SCHEMA_VERSION ? RLConfig::STATE_DIM : RLConfig::STATE_DIM_SCHEMA2)
        , m_gradClip(opt.gradClip)
        , m_seeder(opt.seed)
        , m_onlineNet(m_inputDim, RLConfig::HIDDEN_DIM, RLConfig::ACTION_DIM)
        , m_targetNet(m_inputDim, RLConfig::HIDDEN_DIM, RLConfig::ACTION_DIM)
        , m_optimizer(m_onlineNet->parameters(), torch::optim::AdamOptions(opt.lr))
        , m_epsilon(RLConfig::EPS_START)
        , m_rng(deriveSeed(opt.seed, 1))
        , m_loss(opt.loss)
        , m_double(opt.doubleDqn)
    {
        hardUpdateTarget();
        m_onlineNet->train();
        m_targetNet->eval();
    }

    void  setSeed(std::uint64_t seed) noexcept { m_rng.seed(deriveSeed(seed, 1)); }
    void  setEpsilon(float eps) noexcept { m_epsilon = eps; }
    float getEpsilon() const noexcept { return m_epsilon; }
    void  setEpsilonMin(float m) noexcept { m_epsMin = m; }
    void  decay_epsilon() { m_epsilon = std::max(m_epsMin, m_epsilon * RLConfig::EPS_DECAY); }
    int   inputDim() const noexcept { return m_inputDim; }
    unsigned schema() const noexcept { return m_schema; }
    void  ensureTrainMode() { m_onlineNet->train(); }

    // ── Action selection ──────────────────────────────────────────────────────
    int greedy_action(const float* state) {
        torch::NoGradGuard no_grad;
        auto t = torch::from_blob(const_cast<float*>(state), {1, m_inputDim}, torch::kFloat32);   // first m_inputDim entries
        return static_cast<int>(m_onlineNet->forward(t).argmax(1).item<std::int64_t>());
    }
    // ε-greedy; the exploration stream is independent of replay sampling and the environment.
    int choose_action(const float* state) {
        if (m_rng.uniform01() < m_epsilon) return static_cast<int>(m_rng.below(RLConfig::ACTION_DIM));
        return greedy_action(state);
    }
    // ε-greedy with a caller-owned exploration stream and epsilon (per-level schedules).
    int choose_action(const float* state, float epsilon, Rng& rng) {
        if (rng.uniform01() < epsilon) return static_cast<int>(rng.below(RLConfig::ACTION_DIM));
        return greedy_action(state);
    }
    int choose_action(const std::vector<float>& state) { return choose_action(state.data()); }

    // ── Targets (public so tests can check the maths against the formula) ─────
    // Y_i = R_i + (1 - terminated_i) * gamma^k_i * max_a Q_target(s'_i, a)
    torch::Tensor compute_targets(const Batch& b) {
        torch::NoGradGuard no_grad;
        const std::int64_t N = static_cast<std::int64_t>(b.n);
        auto next = inputs(b.nextStates, N);
        torch::Tensor maxNext;                                                           // [N,1]
        if (m_double) {
            auto best = m_onlineNet->forward(next).argmax(1, true);                      // action chosen by the online net
            maxNext = m_targetNet->forward(next).gather(1, best);                        // ... valued by the target net
        } else {
            maxNext = std::get<0>(m_targetNet->forward(next).max(1, true));
        }
        std::vector<float> disc(b.n);
        for (std::size_t i = 0; i < b.n; ++i)
            disc[i] = (1.f - b.terminated[i]) * bootstrapDiscount(RLConfig::GAMMA, b.durations[i]);
        auto discount = torch::from_blob(disc.data(), {N, 1}, torch::kFloat32);
        auto ret = torch::from_blob(const_cast<float*>(b.returns.data()), {N, 1}, torch::kFloat32);
        return ret + discount * maxNext;
    }

    // ── One gradient update ───────────────────────────────────────────────────
    LearnStats learn(const Batch& b, LearnDiag* diag = nullptr) {
        LearnStats st;
        if (b.n == 0) return st;
        const std::int64_t N = static_cast<std::int64_t>(b.n);

        auto states  = inputs(b.states, N);
        auto actions = torch::from_blob(const_cast<std::int64_t*>(b.actions.data()), {N, 1}, torch::kInt64);

        auto current_q = m_onlineNet->forward(states).gather(1, actions);
        auto target_q  = compute_targets(b);
        auto loss = m_loss == LossKind::Huber ? torch::smooth_l1_loss(current_q, target_q)
                                              : torch::mse_loss(current_q, target_q);

        // Optional: gradient of each level's own loss (before the real backward pass frees the graph).
        if (diag && diag->perLevelGrad && b.levels.size() == b.n) {
            auto params = m_onlineNet->parameters();
            for (int l = 0; l < 3; ++l) {
                std::vector<std::int64_t> idx;
                for (std::size_t i = 0; i < b.n; ++i) if (b.levels[i] == l + 1) idx.push_back(static_cast<std::int64_t>(i));
                if (idx.empty()) { diag->levelGradNorm[static_cast<std::size_t>(l)] = std::nanf(""); continue; }
                auto sel = torch::from_blob(idx.data(), {static_cast<std::int64_t>(idx.size())}, torch::kInt64);
                auto lossL = torch::mse_loss(current_q.index_select(0, sel), target_q.index_select(0, sel));
                auto grads = torch::autograd::grad({lossL}, params, {}, /*retain_graph=*/true, /*create_graph=*/false,
                                                   /*allow_unused=*/true);
                double sq = 0;
                for (const auto& g : grads) if (g.defined()) sq += g.pow(2).sum().item<double>();
                diag->levelGradNorm[static_cast<std::size_t>(l)] = static_cast<float>(std::sqrt(sq));
            }
        }

        m_optimizer.zero_grad();
        loss.backward();
        st.gradNorm = static_cast<float>(torch::nn::utils::clip_grad_norm_(m_onlineNet->parameters(), m_gradClip));
        st.gradNormClipped = std::min(st.gradNorm, m_gradClip);
        m_optimizer.step();
        softUpdateTarget();

        // Diagnostics (computed from the pre-update forward pass; cheap on CPU).
        torch::NoGradGuard no_grad;
        auto td = (target_q - current_q).abs();
        st.loss         = loss.item<float>();
        st.meanQ        = current_q.mean().item<float>();
        st.maxAbsQ      = current_q.abs().max().item<float>();
        st.meanTarget   = target_q.mean().item<float>();
        st.maxAbsTarget = target_q.abs().max().item<float>();
        st.meanAbsTd    = td.mean().item<float>();
        st.maxAbsTd     = td.max().item<float>();
        double dur = 0, term = 0;
        for (std::size_t i = 0; i < b.n; ++i) { dur += b.durations[i]; term += b.terminated[i]; }
        st.meanDuration = static_cast<float>(dur / b.n);
        st.terminalFraction = static_cast<float>(term / b.n);
        // per-level breakdown (batch of 64: plain CPU loops)
        {
            const auto qc = current_q.detach().contiguous(), tc = target_q.detach().contiguous();
            const float* qp = qc.data_ptr<float>(); const float* tp = tc.data_ptr<float>();
            for (std::size_t i = 0; i < b.n; ++i) {
                int l = (b.levels.size() == b.n ? static_cast<int>(b.levels[i]) : levelOfState(b.states.data() + i * RLConfig::STATE_DIM)) - 1;
                if (l < 0 || l > 2) l = 0;
                auto& pl = st.level[static_cast<std::size_t>(l)];
                const float e = tp[i] - qp[i];
                ++pl.n; pl.meanQ += qp[i]; pl.meanTarget += tp[i]; pl.meanReturn += b.returns[i];
                pl.meanAbsTd += std::abs(e); pl.maxAbsTd = std::max(pl.maxAbsTd, std::abs(e)); pl.mse += e * e;
            }
            for (auto& pl : st.level) if (pl.n > 0) { const float n = static_cast<float>(pl.n);
                pl.meanQ /= n; pl.meanTarget /= n; pl.meanReturn /= n; pl.meanAbsTd /= n; pl.mse /= n; }
            if (diag) { diag->q.assign(qp, qp + b.n); diag->target.assign(tp, tp + b.n); }
        }
        return st;
    }

    // ── Checkpoints (.pt) ─────────────────────────────────────────────────────
    // A checkpoint is the module's parameter archive plus the key
    // "hydronaut_state_schema" (int64). Files written by the original code have no
    // such key and are schema 1.
    static constexpr const char* kSchemaKey = "hydronaut_state_schema";

    // State schema of a checkpoint: 1 when the key is absent, -1 if unreadable.
    static int checkpoint_schema(const std::string& path) noexcept {
        try {
            torch::serialize::InputArchive ar;
            ar.load_from(path);
            torch::Tensor t;
            if (ar.try_read(kSchemaKey, t)) return static_cast<int>(t.item<std::int64_t>());
            return static_cast<int>(RLConfig::LEGACY_STATE_SCHEMA);
        } catch (...) {
            return -1;
        }
    }

    // Atomically writes the online network. Refuses to replace an existing checkpoint
    // of a different schema (that is how the original, schema-1 checkpoint is protected).
    void save_model(const std::string& path) {
        refuseProtectedName(path);
        refuseForeignOverwrite(path, checkpoint_schema(path), "checkpoint");
        const std::string tmp = path + ".tmp";
        torch::serialize::OutputArchive ar;
        m_onlineNet->save(ar);
        ar.write(kSchemaKey, torch::tensor(static_cast<std::int64_t>(m_schema)));
        ar.save_to(tmp);
        if (std::rename(tmp.c_str(), path.c_str()) != 0)
            throw std::runtime_error("DQNAgent: failed to move checkpoint into place: " + path);
        std::cout << "[DQNAgent] Model saved to: " << path << "\n";
    }

    // Loads a checkpoint of this agent's schema. A checkpoint of an older schema (1: original,
    // 2: previous 55-feature layout) is rejected unless allowLegacySchema, and then only by an agent
    // that was itself created with a legacy schema (55 inputs), because the weight shapes differ.
    void load_model(const std::string& path, bool allowLegacySchema = false) {
        const int schema = checkpoint_schema(path);
        if (schema < 0) throw std::runtime_error("DQNAgent: cannot read checkpoint: " + path);
        const bool older = schema == static_cast<int>(RLConfig::LEGACY_STATE_SCHEMA) ||
                           schema == static_cast<int>(RLConfig::PREVIOUS_STATE_SCHEMA);
        const bool ok = schema == static_cast<int>(m_schema) || (allowLegacySchema && older);
        if (!ok)
            throw std::runtime_error("DQNAgent: checkpoint " + path + " uses state schema " + std::to_string(schema) +
                                     " but this build uses schema " + std::to_string(m_schema) +
                                     " (observation layout changed; see ObservationSchema.hpp). Train a new model.");
        if (older && m_inputDim != RLConfig::STATE_DIM_SCHEMA2)
            throw std::runtime_error("DQNAgent: checkpoint " + path + " (schema " + std::to_string(schema) +
                                     ") has 55 inputs; load it with DQNAgent::Options{.schema = 2}.");
        torch::serialize::InputArchive ar;
        ar.load_from(path);
        m_onlineNet->load(ar);
        hardUpdateTarget();
        m_onlineNet->train();
        std::cout << "[DQNAgent] Model loaded from: " << path << " (state schema " << schema << ")\n";
    }

    // ── Native-inference export & parity helpers ──────────────────────────────
    NativeDQN::Parameters native_parameters() const {
        torch::NoGradGuard no_grad;
        auto grab = [](const torch::Tensor& t, std::vector<std::int64_t> shape, const char* name) {
            if (t.sizes().vec() != shape)
                throw std::runtime_error(std::string("DQNAgent: unexpected shape for ") + name);
            auto c = t.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
            const float* p = c.data_ptr<float>();
            return std::vector<float>(p, p + c.numel());
        };
        const std::int64_t I = m_inputDim, H = RLConfig::HIDDEN_DIM, O = RLConfig::ACTION_DIM;
        NativeDQN::Parameters out;
        out.inputDim = static_cast<std::size_t>(m_inputDim);
        out.w1 = grab(m_onlineNet->fc1->weight, {H, I}, "fc1.weight");
        out.b1 = grab(m_onlineNet->fc1->bias,   {H},    "fc1.bias");
        out.w2 = grab(m_onlineNet->fc2->weight, {H, H}, "fc2.weight");
        out.b2 = grab(m_onlineNet->fc2->bias,   {H},    "fc2.bias");
        out.w3 = grab(m_onlineNet->fc3->weight, {O, H}, "fc3.weight");
        out.b3 = grab(m_onlineNet->fc3->bias,   {O},    "fc3.bias");
        return out;
    }

    // Writes the native model, tagged with `schema` (this agent's schema by default; the
    // exporter passes 1 for a legacy checkpoint). Refuses to replace a native model of another schema
    // and never writes to a protected model name.
    void export_native_model(const std::string& path, unsigned schema = 0) const {
        if (schema == 0) schema = m_schema;
        refuseProtectedName(path);
        const int existing = NativeDQN::peek_state_schema(path);
        if (existing != -1 && existing != static_cast<int>(schema))
            throw std::runtime_error("DQNAgent: refusing to overwrite native model " + path + " (state schema " +
                                     std::to_string(existing) + ") with schema " + std::to_string(schema));
        NativeDQN::save_model(path, native_parameters(), schema);
    }

    std::vector<float> predict_q_values(const std::vector<float>& state) {
        requireStateSize(state.size());
        torch::NoGradGuard no_grad;
        auto t = torch::from_blob(const_cast<float*>(state.data()), {1, m_inputDim}, torch::kFloat32);
        auto q = m_onlineNet->forward(t).to(torch::kCPU).contiguous();
        const float* p = q.data_ptr<float>();
        return std::vector<float>(p, p + RLConfig::ACTION_DIM);
    }

    // Q-values of the TARGET network (tests of the Bellman target).
    std::vector<float> predict_target_q_values(const std::vector<float>& state) {
        requireStateSize(state.size());
        torch::NoGradGuard no_grad;
        auto t = torch::from_blob(const_cast<float*>(state.data()), {1, m_inputDim}, torch::kFloat32);
        auto q = m_targetNet->forward(t).to(torch::kCPU).contiguous();
        const float* p = q.data_ptr<float>();
        return std::vector<float>(p, p + RLConfig::ACTION_DIM);
    }

    std::vector<double> predict_q_values_f64(const std::vector<float>& state) {
        requireStateSize(state.size());
        torch::NoGradGuard no_grad;
        auto x = torch::from_blob(const_cast<float*>(state.data()), {1, m_inputDim}, torch::kFloat32).to(torch::kDouble);
        auto h = torch::relu(torch::linear(x, m_onlineNet->fc1->weight.to(torch::kDouble), m_onlineNet->fc1->bias.to(torch::kDouble)));
        h = torch::relu(torch::linear(h, m_onlineNet->fc2->weight.to(torch::kDouble), m_onlineNet->fc2->bias.to(torch::kDouble)));
        auto q = torch::linear(h, m_onlineNet->fc3->weight.to(torch::kDouble), m_onlineNet->fc3->bias.to(torch::kDouble)).contiguous();
        const double* p = q.data_ptr<double>();
        return std::vector<double>(p, p + RLConfig::ACTION_DIM);
    }

    std::vector<std::vector<float>> predict_q_values_batch(const std::vector<std::vector<float>>& states) {
        if (states.empty()) return {};
        std::vector<float> flat;
        flat.reserve(states.size() * RLConfig::STATE_DIM);
        for (const auto& s : states) {
            requireStateSize(s.size());
            flat.insert(flat.end(), s.begin(), s.begin() + m_inputDim);
        }
        torch::NoGradGuard no_grad;
        auto t = torch::from_blob(flat.data(), {static_cast<std::int64_t>(states.size()), m_inputDim}, torch::kFloat32);
        auto q = m_onlineNet->forward(t).to(torch::kCPU).contiguous();
        const float* p = q.data_ptr<float>();
        std::vector<std::vector<float>> out(states.size());
        for (std::size_t i = 0; i < states.size(); ++i)
            out[i].assign(p + i * RLConfig::ACTION_DIM, p + (i + 1) * RLConfig::ACTION_DIM);
        return out;
    }

private:
    struct Seeder { explicit Seeder(std::uint64_t s) { torch::manual_seed(s); } };

    // A batch is stored with STATE_DIM floats per row; the network reads the first m_inputDim of them.
    torch::Tensor inputs(const std::vector<float>& flat, std::int64_t n) const {
        auto t = torch::from_blob(const_cast<float*>(flat.data()), {n, RLConfig::STATE_DIM}, torch::kFloat32);
        if (m_inputDim == RLConfig::STATE_DIM) return t;
        return t.narrow(1, 0, m_inputDim).contiguous();
    }
    void requireStateSize(std::size_t n) const {
        if (n != static_cast<std::size_t>(RLConfig::STATE_DIM) && n != static_cast<std::size_t>(m_inputDim))
            throw std::invalid_argument("DQNAgent: expected " + std::to_string(m_inputDim) + " state features, got " + std::to_string(n));
    }
    static void refuseProtectedName(const std::string& path) {
        if (RLConfig::isProtectedModelName(path))
            throw std::runtime_error("DQNAgent: refusing to write to " + path +
                                     ": it is a protected baseline model name (original / schema 2). Choose another output path.");
    }
    void refuseForeignOverwrite(const std::string& path, int existingSchema, const char* what) const {
        if (existingSchema == -1) return;   // nothing there, or not ours
        if (existingSchema != static_cast<int>(m_schema))
            throw std::runtime_error(std::string("DQNAgent: refusing to overwrite ") + what + " " + path +
                                     " (state schema " + std::to_string(existingSchema) + ") with schema " +
                                     std::to_string(m_schema) + ". Choose another output path.");
    }

    void hardUpdateTarget() {
        auto online = m_onlineNet->parameters(), target = m_targetNet->parameters();
        torch::NoGradGuard no_grad;
        for (std::size_t i = 0; i < online.size(); ++i) target[i].copy_(online[i]);
    }
    void softUpdateTarget() {
        torch::NoGradGuard no_grad;
        auto online = m_onlineNet->parameters(), target = m_targetNet->parameters();
        for (std::size_t i = 0; i < online.size(); ++i)
            target[i].copy_(RLConfig::TAU * online[i] + (1.f - RLConfig::TAU) * target[i]);
    }

    unsigned           m_schema;
    int                m_inputDim;
    float              m_gradClip;
    float              m_epsMin = RLConfig::EPS_END;
    Seeder             m_seeder;      // must precede the networks: seeds LibTorch before init
    DQNNet             m_onlineNet;
    DQNNet             m_targetNet;
    torch::optim::Adam m_optimizer;
    float              m_epsilon;
    Rng                m_rng;
    LossKind           m_loss;
    bool               m_double = false;
};
