// ─── eval_native_vs_torch ─────────────────────────────────────────────────────
// Gameplay-level comparison of the framework-free NativeDQN policy and the LibTorch
// policy on the real simulation, headless. Development tool (needs LibTorch).
//
// Per level and action-hold setting it reports:
//  A. LOCKSTEP   the native policy drives the game; at every decision the SAME observation
//                is evaluated by LibTorch too. Q-values (against the rigorous float32
//                rounding bound of NativeParity.hpp) and chosen actions are compared.
//  B. INDEPENDENT RUNS  the same seeded episodes played once by each policy (plus a second
//                native run). The simulation is deterministic, so a native-vs-native repeat
//                must be identical; native-vs-torch must be identical unless a decision is a
//                numerical tie.
//
//   eval_native_vs_torch [--checkpoint hydronaut_dqn_v2.pt] [--bin file.bin] [--episodes N]
//                        [--max-frames N] [--levels 123] [--allow-legacy-schema]
//
// "Identical inference" is not "good policy": mean performance is printed as well.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <unistd.h>

#include "DQNAgent.hpp"
#include "Episode.hpp"
#include "MaskLoader.hpp"
#include "NativeDQN.hpp"
#include "NativeParity.hpp"
#include "RLConfig.hpp"

namespace {
constexpr int A = RLConfig::ACTION_DIM;

struct Run {
    int frames = 0; double reward = 0; int treasures = 0; bool died = false;
    std::vector<int> actions;
    double maxDq = 0, maxQ = 0; std::size_t mismatches = 0, decisions = 0, boundViolations = 0;
};

enum class Driver { Native, Torch };

Run play(const MaskLibrary& masks, int level, std::uint64_t seed, int holdMin, int holdMax, int maxFrames, Driver driver,
         DQNAgent& torchAgent, const NativeDQN& native, const NativeDQN::Parameters& params, bool lockstep) {
    const SimConfig sc = gameplayConfig(static_cast<LevelId>(level), maxFrames);
    Simulation sim(masks, sc);
    sim.reset(envSeedOf(seed));
    ActionHolder holder(holdMin, holdMax, holdSeedOf(seed));
    Run run;
    std::vector<float> obs(RLConfig::STATE_DIM);
    int action = kActionIdle;
    for (;;) {
        if (holder.needsDecision()) {
            sim.observe(obs.data());
            const std::vector<float> state(obs.begin(), obs.begin() + static_cast<std::ptrdiff_t>(native.input_dim()));   // schema-2 models read the first 55
            if (driver == Driver::Native) action = native.choose_action(state);
            else { const auto q = torchAgent.predict_q_values(state); action = static_cast<int>(std::distance(q.begin(), std::max_element(q.begin(), q.end()))); }
            if (lockstep) {
                const auto tq = torchAgent.predict_q_values(state);
                const auto nq = native.q_values(state);
                const auto fw = NativeParity::forward(params, state.data());
                for (int i = 0; i < A; ++i) {
                    run.maxDq = std::max(run.maxDq, double(std::abs(tq[i] - nq[i])));
                    run.maxQ  = std::max(run.maxQ, std::abs(fw.q[i]));
                    if (std::abs(double(tq[i]) - fw.q[i]) > fw.bound[i] || std::abs(double(nq[i]) - fw.q[i]) > fw.bound[i]) ++run.boundViolations;
                }
                if (static_cast<int>(std::distance(tq.begin(), std::max_element(tq.begin(), tq.end()))) != NativeDQN::argmax(nq)) ++run.mismatches;
            }
            run.actions.push_back(action);
            ++run.decisions;
            holder.startHold();
        }
        const StepResult r = sim.step(action);
        holder.consumeFrame();
        run.reward += r.reward;
        ++run.frames;
        if (r.done()) { run.died = r.terminated; break; }
    }
    run.treasures = sim.treasuresCollected();
    return run;
}
}  // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    std::string checkpoint = RLConfig::MODEL_PATH, binPath, levels = "123";
    int episodes = 10, maxFrames = 6000;
    bool allowLegacy = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--checkpoint" && i + 1 < argc) checkpoint = argv[++i];
        else if (a == "--bin" && i + 1 < argc) binPath = argv[++i];
        else if (a == "--episodes" && i + 1 < argc) episodes = std::stoi(argv[++i]);
        else if (a == "--max-frames" && i + 1 < argc) maxFrames = std::stoi(argv[++i]);
        else if (a == "--levels" && i + 1 < argc) levels = argv[++i];
        else if (a == "--allow-legacy-schema") allowLegacy = true;
        else { std::cerr << "usage: eval_native_vs_torch [--checkpoint P] [--bin P] [--episodes N] [--max-frames N] [--levels 123] [--allow-legacy-schema]\n"; return 2; }
    }
    try {
        const MaskLibrary masks = loadMaskLibrary(".");
        const int schema = DQNAgent::checkpoint_schema(checkpoint);
        if (schema < 0) throw std::runtime_error("cannot read checkpoint " + checkpoint);
        DQNAgent::Options ao;
        ao.schema = static_cast<unsigned>(schema);
        DQNAgent torchAgent(ao);
        torchAgent.load_model(checkpoint, allowLegacy);
        NativeDQN::LoadOptions lopt; lopt.allowLegacySchema = allowLegacy;
        std::string tmpBin;
        if (binPath.empty()) {
            tmpBin = (fs::temp_directory_path() / ("hydronaut_eval_" + std::to_string(::getpid()) + ".bin")).string();
            torchAgent.export_native_model(tmpBin, static_cast<unsigned>(schema));
            binPath = tmpBin;
        }
        NativeDQN native;
        native.load_model(binPath, lopt);
        if (tmpBin.empty()) {
            const auto tp = torchAgent.native_parameters(), np = native.parameters();
            const bool same = tp.w1 == np.w1 && tp.b1 == np.b1 && tp.w2 == np.w2 && tp.b2 == np.b2 && tp.w3 == np.w3 && tp.b3 == np.b3;
            std::cout << "supplied .bin parameters " << (same ? "MATCH" : "DO NOT MATCH") << " the checkpoint bit-for-bit\n";
            if (!same) return 1;
        }
        const NativeDQN::Parameters params = native.parameters();

        struct HoldCfg { const char* name; int lo, hi; };
        const HoldCfg holds[] = {{"training hold 4-8", RLConfig::HOLD_MIN, RLConfig::HOLD_MAX}, {"slow hold 15-60", 15, 60}};
        bool ok = true;
        std::cout << "checkpoint: " << checkpoint << " (state schema " << schema << ")   native model: " << binPath
                  << "\nepisodes/config: " << episodes << "  max frames/episode: " << maxFrames << "\n";
        for (char lc : levels) {
            const int level = lc - '0';
            if (level < 1 || level > 3) continue;
            for (const auto& h : holds) {
                std::cout << "\n=== Level " << level << " | " << h.name << " ===\n";
                double maxDq = 0, maxQ = 0; std::size_t mism = 0, decisions = 0, viol = 0;
                double fN = 0, fT = 0, rN = 0, rT = 0; int tN = 0, tT = 0;
                int sameActions = 0, nativeRepeatSame = 0;
                for (int e = 0; e < episodes; ++e) {
                    const std::uint64_t seed = episodeSeed(2024, level, e);
                    const Run lock = play(masks, level, seed, h.lo, h.hi, maxFrames, Driver::Native, torchAgent, native, params, true);
                    maxDq = std::max(maxDq, lock.maxDq); maxQ = std::max(maxQ, lock.maxQ); viol += lock.boundViolations;
                    mism += lock.mismatches; decisions += lock.decisions;
                    const Run n1 = play(masks, level, seed, h.lo, h.hi, maxFrames, Driver::Native, torchAgent, native, params, false);
                    const Run t1 = play(masks, level, seed, h.lo, h.hi, maxFrames, Driver::Torch,  torchAgent, native, params, false);
                    const Run n2 = play(masks, level, seed, h.lo, h.hi, maxFrames, Driver::Native, torchAgent, native, params, false);
                    sameActions += n1.actions == t1.actions;
                    nativeRepeatSame += (n1.actions == n2.actions && n1.frames == n2.frames && n1.reward == n2.reward);
                    fN += n1.frames; fT += t1.frames; rN += n1.reward; rT += t1.reward; tN += n1.treasures; tT += t1.treasures;
                }
                std::cout << std::fixed << std::setprecision(1)
                          << "A. lockstep: " << decisions << " decisions, max|dQ| = " << std::scientific << std::setprecision(3) << maxDq
                          << " (max|Q| " << std::fixed << std::setprecision(1) << maxQ << "), action mismatches = " << mism
                          << ", outside float32 rounding bound = " << viol << "\n"
                          << "B. identical action sequence native vs torch: " << sameActions << "/" << episodes
                          << " | native vs native repeat: " << nativeRepeatSame << "/" << episodes << " (must be all)\n"
                          << "   mean frames  native " << fN / episodes << " | torch " << fT / episodes
                          << "   mean reward native " << rN / episodes << " | torch " << rT / episodes
                          << "   treasures native " << tN << " | torch " << tT << "\n";
                if (mism != 0 || viol != 0 || nativeRepeatSame != episodes) ok = false;
            }
        }
        if (!tmpBin.empty()) std::remove(tmpBin.c_str());
        std::cout << "\nLOCKSTEP RESULT: " << (ok ? "PASS" : "FAIL")
                  << " (0 action mismatches, all float32 Q-values within the rigorous rounding bound, deterministic repeats)\n";
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "eval_native_vs_torch: " << e.what() << "\n";
        return 1;
    }
}
