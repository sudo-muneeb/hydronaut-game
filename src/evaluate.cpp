// ─── evaluate_hydronaut ──────────────────────────────────────────────────────
// Evaluates FROZEN policies on fixed environment seeds, headless and Torch-free.
//
//   evaluate_hydronaut [options]
//     --model PATH        exported native model of the CURRENT schema (hydronaut_dqn_v3.bin); omit to skip it
//     --label NAME        name under which that model appears in the output    (default dqn)
//     --baseline-model P  a SCHEMA-2 model (hydronaut_dqn_v2.bin), loaded read-only with the explicit legacy
//                         option and fed the first 55 observation features (= schema 2); policy "dqn_v2"
//     --policies LIST     comma list from random,heuristic,dqn,baseline    (default: all available)
//     --levels STR        e.g. 123                                   (default 123)
//     --episodes N        episodes per policy per level              (default 30)
//     --seed S            master seed; episode k of level L uses episodeSeed(S, L, k)   (default 1000)
//     --hold MIN MAX      action hold in frames, IDENTICAL for every policy (default 4 8)
//     --max-steps N       frames per episode before truncation       (default 8000)
//     --idle-timeout      apply the experimental idle-timeout rule to EVERY policy (off by default, like the real game)
//     --csv-dir DIR       write eval_summary.csv and eval_episodes.csv
//     --assets DIR        directory containing assets/               (default .)
//
// Every policy sees exactly the same environment seeds, the same action-holding rules and
// the same gameplay rules (SimConfig from gameplayConfig(): no idle timeout unless requested).
//
// Metrics: mean/std episode reward, survival time (frames / 60), episode length in frames,
// treasure collections, and completion rate = share of episodes that reached the time
// limit alive (truncated, not terminated).
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "Episode.hpp"
#include "MaskLoader.hpp"

namespace {
struct Options {
    std::string model, baselineModel, baselineLabel = "dqn_v2", label = "dqn", policies = "random,heuristic,dqn,baseline", levels = "123", csvDir, assets = ".";
    bool idleTimeout = false;
    int episodes = 30, holdMin = RLConfig::HOLD_MIN, holdMax = RLConfig::HOLD_MAX, maxSteps = RLConfig::MAX_STEPS;
    std::uint64_t seed = 1000;
};

bool parse(int argc, char** argv, Options& o) {
    auto need = [&](int i, int n) { if (i + n >= argc) { std::cerr << argv[i] << " needs " << n << " value(s)\n"; return false; } return true; };
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--model")         { if (!need(i,1)) return false; o.model = argv[++i]; }
            else if (a == "--baseline-model") { if (!need(i,1)) return false; o.baselineModel = argv[++i]; }
            else if (a == "--baseline-label") { if (!need(i,1)) return false; o.baselineLabel = argv[++i]; }
            else if (a == "--label")    { if (!need(i,1)) return false; o.label = argv[++i]; }
            else if (a == "--idle-timeout") o.idleTimeout = true;
            else if (a == "--policies") { if (!need(i,1)) return false; o.policies = argv[++i]; }
            else if (a == "--levels")   { if (!need(i,1)) return false; o.levels = argv[++i]; }
            else if (a == "--episodes") { if (!need(i,1)) return false; o.episodes = std::stoi(argv[++i]); }
            else if (a == "--seed")     { if (!need(i,1)) return false; o.seed = std::stoull(argv[++i]); }
            else if (a == "--hold")     { if (!need(i,2)) return false; o.holdMin = std::stoi(argv[++i]); o.holdMax = std::stoi(argv[++i]); }
            else if (a == "--max-steps"){ if (!need(i,1)) return false; o.maxSteps = std::stoi(argv[++i]); }
            else if (a == "--csv-dir")  { if (!need(i,1)) return false; o.csvDir = argv[++i]; }
            else if (a == "--assets")   { if (!need(i,1)) return false; o.assets = argv[++i]; }
            else { std::cerr << "Unknown option: " << a << "\n"; return false; }
        }
    } catch (const std::exception&) { std::cerr << "Invalid numeric argument\n"; return false; }
    return o.episodes >= 1 && o.holdMin >= 1 && o.holdMax >= o.holdMin && o.maxSteps >= 1;
}

struct Summary {
    int n = 0;
    double meanReward = 0, stdReward = 0, meanFrames = 0, stdFrames = 0, meanDecisions = 0, meanTreasures = 0, completion = 0, deathRate = 0;
};

Summary summarize(const std::vector<EpisodeStats>& v) {
    Summary s;
    s.n = static_cast<int>(v.size());
    if (v.empty()) return s;
    double r = 0, f = 0, d = 0, t = 0; int done = 0, dead = 0;
    for (const auto& e : v) { r += e.reward; f += e.frames; d += e.decisions; t += e.treasures; done += e.truncated; dead += e.terminated; }
    const double n = s.n;
    s.meanReward = r / n; s.meanFrames = f / n; s.meanDecisions = d / n; s.meanTreasures = t / n;
    s.completion = done / n; s.deathRate = dead / n;
    double vr = 0, vf = 0;
    for (const auto& e : v) { vr += (e.reward - s.meanReward) * (e.reward - s.meanReward); vf += (e.frames - s.meanFrames) * (e.frames - s.meanFrames); }
    s.stdReward = n > 1 ? std::sqrt(vr / (n - 1)) : 0.0;
    s.stdFrames = n > 1 ? std::sqrt(vf / (n - 1)) : 0.0;
    return s;
}

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) out.push_back(t);
    return out;
}
}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse(argc, argv, opt)) return EXIT_FAILURE;
    try {
        const MaskLibrary masks = loadMaskLibrary(opt.assets);

        NativeDQN model, baseline;
        const bool haveModel = !opt.model.empty(), haveBaseline = !opt.baselineModel.empty();
        if (haveModel) model.load_model(opt.model);   // strict: rejects schema-1/2 and corrupt models
        if (haveBaseline) {
            NativeLoadOptions lo;
            lo.allowLegacySchema = true;              // explicit: the schema-2 baseline is evaluated read-only
            baseline.load_model(opt.baselineModel, lo);
            if (baseline.state_schema() != RLConfig::PREVIOUS_STATE_SCHEMA) throw std::runtime_error("--baseline-model must be a schema-2 model");
        }
        const std::string dqnLabel = opt.label, baselineLabel = opt.baselineLabel;

        std::vector<std::string> names;
        for (const std::string& p : split(opt.policies)) {
            if (p == "dqn" && !haveModel) continue;
            if (p == "baseline" && !haveBaseline) continue;
            if (p != "random" && p != "heuristic" && p != "dqn" && p != "baseline") { std::cerr << "unknown policy: " << p << "\n"; return EXIT_FAILURE; }
            names.push_back(p);
        }
        if (names.empty()) { std::cerr << "no policy to evaluate\n"; return EXIT_FAILURE; }

        std::ofstream sumCsv, epCsv;
        if (!opt.csvDir.empty()) {
            std::filesystem::create_directories(opt.csvDir);
            sumCsv.open(opt.csvDir + "/eval_summary.csv");
            epCsv.open(opt.csvDir + "/eval_episodes.csv");
            sumCsv << "policy,level,episodes,seed,hold_min,hold_max,max_steps,mean_reward,std_reward,mean_survival_s,mean_frames,std_frames,"
                      "mean_decisions,mean_treasures,completion_rate,death_rate,idle_timeout,dash_share,sonar_share";
            for (int a = 0; a < kActionCount; ++a) sumCsv << ",action_share" << a;
            sumCsv << "\n";
            epCsv << "policy,level,episode,env_seed,reward,frames,survival_s,decisions,treasures,score,terminated,truncated,end_reason,dash_decisions,sonar_decisions";
            for (int a = 0; a < kActionCount; ++a) epCsv << ",act" << a;
            epCsv << "\n";
        }

        std::cout << "evaluate_hydronaut: " << opt.episodes << " episodes/level, master seed " << opt.seed << ", hold " << opt.holdMin << "-"
                  << opt.holdMax << ", max " << opt.maxSteps << " frames, idle timeout " << (opt.idleTimeout ? "ON" : "off") << ", state schema " << RLConfig::STATE_SCHEMA_VERSION << "\n"
                  << "completion = reached the time limit alive.  survival = frames/60.\n\n";
        std::cout << std::left << std::setw(10) << "policy" << std::setw(6) << "level" << std::right << std::setw(18) << "reward (mean±sd)"
                  << std::setw(12) << "survival_s" << std::setw(10) << "frames" << std::setw(10) << "treasure" << std::setw(11) << "complete" << std::setw(8) << "deaths" << "\n";

        for (char lc : opt.levels) {
            const int level = lc - '0';
            if (level < 1 || level > 3) continue;
            for (const std::string& name : names) {
                std::unique_ptr<IPolicy> policy;
                if (name == "random") policy = std::make_unique<RandomPolicy>();
                else if (name == "heuristic") policy = std::make_unique<HeuristicPolicy>();
                else if (name == "baseline") policy = std::make_unique<NativePolicy>(baseline, baselineLabel.c_str());
                else policy = std::make_unique<NativePolicy>(model, dqnLabel.c_str());
                const std::string shown = name == "dqn" ? dqnLabel : (name == "baseline" ? baselineLabel : name);

                EpisodeConfig ec;
                ec.level = static_cast<LevelId>(level);
                ec.holdMin = opt.holdMin; ec.holdMax = opt.holdMax; ec.maxSteps = opt.maxSteps; ec.idleTimeout = opt.idleTimeout;
                std::vector<EpisodeStats> stats;
                for (int k = 0; k < opt.episodes; ++k) {
                    const std::uint64_t es = episodeSeed(opt.seed, level, k);
                    stats.push_back(runEpisode(masks, ec, *policy, es));
                    if (epCsv) {
                        const EpisodeStats& s = stats.back();
                        int dash = 0, sonar = 0;
                        for (int a = 0; a < kActionCount; ++a) {
                            const int n = s.actionCounts[static_cast<std::size_t>(a)];
                            if (decodeAction(a).dash) dash += n;
                            if (decodeAction(a).sonar) sonar += n;
                        }
                        epCsv << shown << ',' << level << ',' << k << ',' << envSeedOf(es) << ',' << s.reward << ',' << s.frames << ','
                              << s.frames / 60.0 << ',' << s.decisions << ',' << s.treasures << ',' << s.score << ',' << s.terminated << ','
                              << s.truncated << ',' << (s.reason == EndReason::Collision ? "collision" : s.reason == EndReason::IdleTimeout ? "idle_timeout" : "time_limit")
                              << ',' << dash << ',' << sonar;
                        for (int a = 0; a < kActionCount; ++a) epCsv << ',' << s.actionCounts[static_cast<std::size_t>(a)];
                        epCsv << '\n';
                    }
                }
                const Summary s = summarize(stats);
                std::ostringstream rw; rw << std::fixed << std::setprecision(1) << s.meanReward << " ± " << s.stdReward;
                std::cout << std::left << std::setw(10) << shown << std::setw(6) << level << std::right << std::setw(18) << rw.str()
                          << std::setw(12) << std::setprecision(2) << std::fixed << s.meanFrames / 60.0 << std::setw(10) << std::setprecision(0) << s.meanFrames
                          << std::setw(10) << std::setprecision(2) << s.meanTreasures << std::setw(10) << std::setprecision(0) << 100.0 * s.completion << "%"
                          << std::setw(7) << 100.0 * s.deathRate << "%" << std::defaultfloat << "\n";
                if (sumCsv) {
                    std::array<double, kActionCount> share{}; double totalDec = 0;
                    for (const auto& e : stats) for (int a = 0; a < kActionCount; ++a) { share[static_cast<std::size_t>(a)] += e.actionCounts[static_cast<std::size_t>(a)]; totalDec += e.actionCounts[static_cast<std::size_t>(a)]; }
                    double dashShare = 0, sonarShare = 0;
                    for (int a = 0; a < kActionCount; ++a) {
                        share[static_cast<std::size_t>(a)] = totalDec ? share[static_cast<std::size_t>(a)] / totalDec : 0.0;
                        if (decodeAction(a).dash) dashShare += share[static_cast<std::size_t>(a)];
                        if (decodeAction(a).sonar) sonarShare += share[static_cast<std::size_t>(a)];
                    }
                    sumCsv << shown << ',' << level << ',' << s.n << ',' << opt.seed << ',' << opt.holdMin << ',' << opt.holdMax << ',' << opt.maxSteps << ','
                           << s.meanReward << ',' << s.stdReward << ',' << s.meanFrames / 60.0 << ',' << s.meanFrames << ',' << s.stdFrames << ','
                           << s.meanDecisions << ',' << s.meanTreasures << ',' << s.completion << ',' << s.deathRate << ',' << opt.idleTimeout << ',' << dashShare << ',' << sonarShare;
                    for (int a = 0; a < kActionCount; ++a) sumCsv << ',' << share[static_cast<std::size_t>(a)];
                    sumCsv << '\n';
                }
            }
        }
        if (!opt.csvDir.empty()) std::cout << "\nCSV written to " << opt.csvDir << "/eval_summary.csv and eval_episodes.csv\n";
    } catch (const std::exception& e) {
        std::cerr << "evaluate_hydronaut: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
