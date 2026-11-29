// ─── export_hydronaut_model ───────────────────────────────────────────────────
// Converts a trained LibTorch checkpoint (hydronaut_dqn.pt, written by
// DQNAgent::save_model) into the framework-free binary format read by
// NativeDQN / play_hydronaut. Needs LibTorch (development build only).
//
//   export_hydronaut_model [--allow-legacy-schema] [input.pt] [output.bin]
//
// State schema: a checkpoint records the observation schema it was trained on
// (DQNAgent::checkpoint_schema; files from the original code have none = schema 1).
// A checkpoint whose schema differs from this build's (RLConfig::STATE_SCHEMA_VERSION = 3)
// is REJECTED, because the exported model would silently misread today's observations.
// --allow-legacy-schema exports a schema-1 or schema-2 checkpoint (55 inputs) anyway, tagged
// with its own schema in the output header, for inspection and the numerical parity tests only;
// the game and play_hydronaut refuse such a file. The output must not be a protected baseline
// name (hydronaut_dqn.bin, hydronaut_dqn_v2.bin ...).
//
// Guarantees:
//   • The .pt is only READ (torch::load). It is never written, renamed, or
//     replaced; the output path must differ from the input path.
//   • The network is not retrained or re-initialised; the parameters of the
//     loaded checkpoint are copied verbatim.
//   • After writing, the .bin is re-read and verified; any failure deletes the
//     output and exits non-zero:
//       (a) every tensor is bit-identical to the LibTorch parameters;
//       (b) on random inputs, the float64 forward pass of the exported weights
//           equals LibTorch's own float64 forward pass (same function);
//       (c) native float32 and LibTorch float32 outputs both lie within the
//           rigorous float32 rounding bound of that function (NativeParity.hpp);
//       (d) the arg-max action agrees (a disagreement is tolerated only if the
//           top-2 gap is below the rounding bound, i.e. a true numerical tie).
//     The largest float32 |dQ| between the two engines is printed. NOTE: it is
//     NOT required to be < 1e-5: for checkpoints with large Q-values one float32
//     ULP exceeds that (see test_native_parity), which is why (b)-(d) are used.
#include "DQNAgent.hpp"
#include "NativeDQN.hpp"
#include "RLConfig.hpp"
#include "NativeParity.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <iterator>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
bool bitwiseEqual(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}
} // namespace

int main(int argc, char** argv) {
    bool allowLegacy = false;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--allow-legacy-schema") allowLegacy = true;
        else if (!a.empty() && a[0] == '-') { std::cerr << "Unknown option: " << a << "\n"; return 2; }
        else pos.push_back(a);
    }
    if (pos.size() > 2) {
        std::cerr << "Usage: export_hydronaut_model [--allow-legacy-schema] [input.pt] [output.bin]\n";
        return 2;
    }
    const std::string input  = pos.size() >= 1 ? pos[0] : RLConfig::MODEL_PATH;
    const std::string output = pos.size() >= 2 ? pos[1] : RLConfig::NATIVE_MODEL_PATH;

    namespace fs = std::filesystem;
    try {
        if (!fs::is_regular_file(input)) {
            std::cerr << "Model export failed: checkpoint not found: " << input << "\n";
            return 1;
        }
        std::error_code ec;
        if (fs::exists(output, ec) && fs::equivalent(input, output, ec)) {
            std::cerr << "Model export failed: output must not be the input checkpoint\n";
            return 1;
        }
        const int schema = DQNAgent::checkpoint_schema(input);
        if (schema < 0) {
            std::cerr << "Model export failed: cannot read checkpoint: " << input << "\n";
            return 1;
        }
        if (RLConfig::isProtectedModelName(output)) {
            std::cerr << "Model export failed: " << output << " is a protected baseline model name; choose another output path\n";
            return 1;
        }
        const bool legacy = schema == static_cast<int>(RLConfig::LEGACY_STATE_SCHEMA) || schema == static_cast<int>(RLConfig::PREVIOUS_STATE_SCHEMA);
        if (schema != static_cast<int>(RLConfig::STATE_SCHEMA_VERSION) && !(legacy && allowLegacy)) {
            std::cerr << "Model export failed: " << input << " was trained on state schema " << schema
                      << ", this build uses schema " << RLConfig::STATE_SCHEMA_VERSION
                      << ". The observation layout changed, so the model would misread today's states.\n"
                      << (legacy ? "  (inspection only: pass --allow-legacy-schema to export it tagged as schema " + std::to_string(schema) + ")\n" : "");
            return 1;
        }
        NativeDQN::LoadOptions lopt;
        lopt.allowLegacySchema = legacy && allowLegacy;

        DQNAgent::Options ao;
        ao.schema = static_cast<unsigned>(schema);          // a legacy checkpoint has 55 inputs
        DQNAgent agent(ao);
        agent.load_model(input, lopt.allowLegacySchema);   // read-only
        const NativeDQN::Parameters torchParams = agent.native_parameters();
        agent.export_native_model(output, static_cast<unsigned>(schema));

        try {
            NativeDQN native;
            native.load_model(output, lopt);

            // (a) exact parameter equality, tensor by tensor
            const NativeDQN::Parameters back = native.parameters();
            if (!bitwiseEqual(back.w1, torchParams.w1) || !bitwiseEqual(back.b1, torchParams.b1) ||
                !bitwiseEqual(back.w2, torchParams.w2) || !bitwiseEqual(back.b2, torchParams.b2) ||
                !bitwiseEqual(back.w3, torchParams.w3) || !bitwiseEqual(back.b3, torchParams.b3))
                throw std::runtime_error("exported parameters differ from the checkpoint");

            // (b)-(d) forward-pass verification against LibTorch
            std::mt19937 rng(2345);
            std::uniform_real_distribution<float> sample(-1.f, 1.f);
            double maxAbsError = 0.0, maxF64Diff = 0.0, maxQ = 0.0, boundUse = 0.0;
            int actionMismatches = 0, explainedTies = 0;
            constexpr int kTrials = 256;
            for (int trial = 0; trial < kTrials; ++trial) {
                std::vector<float> state(native.input_dim());
                for (float& f : state) f = sample(rng);
                const auto tq  = agent.predict_q_values(state);
                const auto tq64 = agent.predict_q_values_f64(state);
                const auto nq  = native.q_values(state);
                const auto fw  = NativeParity::forward(back, state.data());
                double slack = 0.0;
                for (std::size_t i = 0; i < NativeDQN::ActionDim; ++i) {
                    maxAbsError = std::max(maxAbsError, double(std::abs(tq[i] - nq[i])));
                    maxQ        = std::max(maxQ, std::abs(fw.q[i]));
                    maxF64Diff  = std::max(maxF64Diff, std::abs(fw.q[i] - tq64[i]) / std::max(1.0, std::abs(tq64[i])));
                    const double en = std::abs(double(nq[i]) - fw.q[i]), et = std::abs(double(tq[i]) - fw.q[i]);
                    if (en > fw.bound[i] || et > fw.bound[i])
                        throw std::runtime_error("float32 output outside the rigorous rounding bound");
                    boundUse = std::max(boundUse, std::max(en, et) / std::max(fw.bound[i], 1e-30));
                    slack = std::max(slack, fw.bound[i]);
                }
                const int ta = static_cast<int>(std::distance(tq.begin(), std::max_element(tq.begin(), tq.end())));
                const int na = NativeDQN::argmax(nq);
                if (ta != na) {
                    std::vector<float> c(tq); std::sort(c.begin(), c.end(), std::greater<float>());
                    if (double(c[0]) - double(c[1]) <= 2.0 * slack) ++explainedTies;
                    else ++actionMismatches;
                }
            }
            if (maxF64Diff > 1e-9)
                throw std::runtime_error("exported weights do not reproduce the LibTorch function (float64)");
            if (actionMismatches != 0)
                throw std::runtime_error("native action differs from LibTorch beyond rounding noise");
            std::cout << "Exported " << NativeDQN::parameterCountFor(native.input_dim()) << " parameters (bit-exact)\n"
                      << "Checked " << kTrials << " random states: float64 function match " << maxF64Diff
                      << ", max |Q| " << maxQ << ", float32 max |dQ| native-vs-LibTorch " << maxAbsError
                      << " (rounding-bound use " << boundUse << "), action mismatches 0"
                      << (explainedTies ? " (+" + std::to_string(explainedTies) + " numerical ties)" : "") << "\n"
                      << "Native CPU inference model: " << output << " (state schema " << schema << ", "
                      << fs::file_size(output) << " bytes)\n";
            if (maxAbsError >= 1e-5)
                std::cout << "Note: float32 |dQ| >= 1e-5 because |Q| reaches " << maxQ
                          << " (1 ULP = " << std::nextafter(float(maxQ), 1e30f) - float(maxQ)
                          << "); verified exact in float64. See test_native_parity.\n";
        } catch (...) {
            std::remove(output.c_str());               // never leave a suspect model behind
            throw;
        }
    } catch (const std::exception& e) {
        std::cerr << "Model export failed: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
