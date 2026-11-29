// ─── train_hydronaut ─────────────────────────────────────────────────────────
// Headless DQN training. No window, no OpenGL context, no display server and no
// frame-rate limit: the Simulation is stepped as fast as the CPU allows. SFML is
// used only to decode the sprite PNGs into collision masks (MaskLoader).
//
//   train_hydronaut [options]
//     --episodes N         total training episodes                 (default 2000)
//     --seed S             master seed: env, exploration, replay, holds, LibTorch init (42)
//     --out PATH           checkpoint to write: the BEST validation checkpoint when validation is
//                          on (default hydronaut_dqn_v3.pt); the final-episode model goes to
//                          <PATH without .pt>_final.pt
//     --native-out PATH    native model of the same checkpoint    (default: --out with .bin)
//     --schedule S         sequential (curriculum by episode fraction) | mixed (random level)
//                          | level1 | level2 | level3 (train a single level; diagnostics)
//     --level-weights A B C   relative episode frequency of levels 1/2/3 under --schedule mixed (default 1 1 1)
//     --hold MIN MAX       action hold in frames                   (default 4 8)
//     --loss mse|huber     TD loss                                 (default mse)
//     --grad-clip X        global gradient-norm clip               (default 10)
//     --lr X               Adam learning rate                      (default 1e-3)
//     --double-dqn         Double DQN target (online net picks a', target net values it); off by default
//
//   Game rules
//     --idle-timeout       apply the experimental idle-timeout rule (OFF by default, like the real game)
//     --max-steps N        frames per episode before truncation    (default 8000)
//
//   Learning algorithm (defaults = the improved configuration; --baseline-589de8a restores the old one)
//     --replay uniform|level-balanced   one shared buffer sampled uniformly (old) | one buffer per level,
//                                       each batch drawn evenly from the levels
//     --buffer-capacity N              uniform: total capacity; level-balanced: capacity PER LEVEL (50000)
//     --eps-schedule episode|decisions  one global eps decayed per episode (old) | per-level eps that falls
//                                       linearly over that level's own decisions
//     --eps-min X                      minimum epsilon (0.08)
//     --eps-horizons H1 H2 H3          decisions per level until eps reaches its minimum
//     --obs-schema 3|2                 3 = 56 features (default); 2 = the old 55-feature network
//     --l1-danger-beta B               level-1 potential-based danger shaping weight (0 = original reward)
//     --reward-scale S1 S2 S3          positive constant per level applied to the STORED reward only
//     --baseline-589de8a               = --replay uniform --eps-schedule episode --obs-schema 2 (with no shaping and
//                                         no scaling): the training algorithm of commit 589de8a. Add --idle-timeout to
//                                         also restore its game rule and reproduce its logs exactly.
//
//   Validation, checkpoints, logs
//     --eval-every N       validate the frozen policy every N episodes (default 100, 0 = off)
//     --eval-episodes K    validation episodes per level and policy (default 50)
//     --val-seed S         master seed of the validation episodes (default RLConfig::VALIDATION_SEED)
//     --ckpt-dir DIR       keep every validated checkpoint here (ckpt_epNNNNN.pt)
//     --log-dir DIR        training_log.csv, validation_log.csv, diag_log.csv, replay_summary.csv, run_summary.csv
//     --batch-log          also write batches.csv: the level composition of every training batch
//     --diag-every U       updates per diagnostics window (default 5000)
//     --assets DIR         directory that contains assets/         (default .)
//     --threads N          LibTorch intra-op threads               (default 1, for reproducibility)
//     --quiet
//
// Validation: every N episodes the frozen policy and the hand-written heuristic play the SAME
// validation episodes on every level (seeds disjoint from training and from the final test set).
// The checkpoint is scored by its WEAKEST level:  score = min over levels of
//     mean(reward_dqn - reward_heuristic) / std(reward_heuristic)         (paired, unit-free),
// so level 2's larger reward scale cannot dominate, and the best-scoring checkpoint is kept.
//
// Transitions are semi-Markov (SemiMdp.hpp): an action held for k frames is one
// transition with R = sum gamma^i r_i and bootstrap factor gamma^k. A collision is a
// TERMINAL transition (no bootstrap); hitting --max-steps is a TRUNCATION (the stored
// final observation is bootstrapped from). A partially held action at the end of an
// episode is still stored, with its true duration.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "DQNAgent.hpp"
#include "Episode.hpp"
#include "Exploration.hpp"
#include "LevelReplay.hpp"
#include "MaskLoader.hpp"
#include "ReplayBuffer.hpp"
#include "RLConfig.hpp"
#include "SemiMdp.hpp"
#include "Simulation.hpp"
#include "TrainEpisode.hpp"

namespace {
using Clock = std::chrono::steady_clock;

struct Options {
    int         episodes = RLConfig::EPISODES;
    std::uint64_t seed   = RLConfig::RANDOM_SEED;
    std::string out      = RLConfig::MODEL_PATH;
    std::string nativeOut;
    std::string schedule = "sequential";
    std::array<unsigned, 3> levelWeights{1u, 1u, 1u};   // relative episode frequency of the levels under --schedule mixed
    int         holdMin  = RLConfig::HOLD_MIN, holdMax = RLConfig::HOLD_MAX;
    LossKind    loss     = LossKind::Mse;
    float       gradClip = RLConfig::GRAD_CLIP;
    float       lr = RLConfig::LR;
    bool        doubleDqn = false;
    bool        idleTimeout = false;
    int         maxSteps = RLConfig::MAX_STEPS;
    std::string replay   = "level-balanced";
    int         bufferCapacity = RLConfig::BUFFER_CAPACITY;
    std::string epsSchedule = "decisions";
    float       epsMin   = RLConfig::EPS_END;
    std::array<std::int64_t, 3> epsHorizons{RLConfig::EPS_HORIZON_L1, RLConfig::EPS_HORIZON_L2, RLConfig::EPS_HORIZON_L3};
    unsigned    obsSchema = RLConfig::STATE_SCHEMA_VERSION;
    float       dangerBeta = 0.f;
    std::array<float, 3> rewardScale{1.f, 1.f, 1.f};
    int         evalEvery = 100, evalEpisodes = 50;
    std::uint64_t valSeed = RLConfig::VALIDATION_SEED;
    std::string ckptDir, logDir;
    bool        batchLog = false;
    int         diagEvery = 5000;
    std::string assets   = ".";
    int         threads  = 1;
    bool        quiet    = false;
    std::string commandLine;
};

bool parse(int argc, char** argv, Options& o) {
    auto need = [&](int i, int n) { if (i + n >= argc) { std::cerr << argv[i] << " needs " << n << " value(s)\n"; return false; } return true; };
    for (int i = 0; i < argc; ++i) { o.commandLine += argv[i]; if (i + 1 < argc) o.commandLine += ' '; }
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--episodes")         { if (!need(i,1)) return false; o.episodes = std::stoi(argv[++i]); }
            else if (a == "--seed")        { if (!need(i,1)) return false; o.seed = std::stoull(argv[++i]); }
            else if (a == "--out")         { if (!need(i,1)) return false; o.out = argv[++i]; }
            else if (a == "--native-out")  { if (!need(i,1)) return false; o.nativeOut = argv[++i]; }
            else if (a == "--schedule")    { if (!need(i,1)) return false; o.schedule = argv[++i]; }
            else if (a == "--level-weights"){ if (!need(i,3)) return false; for (auto& w : o.levelWeights) w = static_cast<unsigned>(std::stoul(argv[++i])); }
            else if (a == "--hold")        { if (!need(i,2)) return false; o.holdMin = std::stoi(argv[++i]); o.holdMax = std::stoi(argv[++i]); }
            else if (a == "--loss")        { if (!need(i,1)) return false; const std::string v = argv[++i];
                                             if (v == "mse") o.loss = LossKind::Mse; else if (v == "huber") o.loss = LossKind::Huber;
                                             else { std::cerr << "--loss must be mse or huber\n"; return false; } }
            else if (a == "--grad-clip")   { if (!need(i,1)) return false; o.gradClip = std::stof(argv[++i]); }
            else if (a == "--lr")          { if (!need(i,1)) return false; o.lr = std::stof(argv[++i]); }
            else if (a == "--double-dqn")  o.doubleDqn = true;
            else if (a == "--idle-timeout") o.idleTimeout = true;
            else if (a == "--max-steps")   { if (!need(i,1)) return false; o.maxSteps = std::stoi(argv[++i]); }
            else if (a == "--replay")      { if (!need(i,1)) return false; o.replay = argv[++i]; }
            else if (a == "--buffer-capacity") { if (!need(i,1)) return false; o.bufferCapacity = std::stoi(argv[++i]); }
            else if (a == "--eps-schedule"){ if (!need(i,1)) return false; o.epsSchedule = argv[++i]; }
            else if (a == "--eps-min")     { if (!need(i,1)) return false; o.epsMin = std::stof(argv[++i]); }
            else if (a == "--eps-horizons"){ if (!need(i,3)) return false; for (auto& h : o.epsHorizons) h = std::stoll(argv[++i]); }
            else if (a == "--obs-schema")  { if (!need(i,1)) return false; o.obsSchema = static_cast<unsigned>(std::stoul(argv[++i])); }
            else if (a == "--l1-danger-beta") { if (!need(i,1)) return false; o.dangerBeta = std::stof(argv[++i]); }
            else if (a == "--reward-scale"){ if (!need(i,3)) return false; for (auto& s : o.rewardScale) s = std::stof(argv[++i]); }
            else if (a == "--baseline-589de8a") {
                o.replay = "uniform"; o.epsSchedule = "episode"; o.obsSchema = RLConfig::PREVIOUS_STATE_SCHEMA;
            }
            else if (a == "--eval-every" || a == "--val-every")        { if (!need(i,1)) return false; o.evalEvery = std::stoi(argv[++i]); }
            else if (a == "--eval-episodes" || a == "--val-episodes")  { if (!need(i,1)) return false; o.evalEpisodes = std::stoi(argv[++i]); }
            else if (a == "--val-seed")    { if (!need(i,1)) return false; o.valSeed = std::stoull(argv[++i]); }
            else if (a == "--ckpt-dir")    { if (!need(i,1)) return false; o.ckptDir = argv[++i]; }
            else if (a == "--log-dir")     { if (!need(i,1)) return false; o.logDir = argv[++i]; }
            else if (a == "--batch-log")   o.batchLog = true;
            else if (a == "--diag-every")  { if (!need(i,1)) return false; o.diagEvery = std::stoi(argv[++i]); }
            else if (a == "--assets")      { if (!need(i,1)) return false; o.assets = argv[++i]; }
            else if (a == "--threads")     { if (!need(i,1)) return false; o.threads = std::stoi(argv[++i]); }
            else if (a == "--quiet")       o.quiet = true;
            else { std::cerr << "Unknown option: " << a << "\n"; return false; }
        }
    } catch (const std::exception&) { std::cerr << "Invalid numeric argument\n"; return false; }
    bool bad = o.episodes < 1 || o.holdMin < 1 || o.holdMax < o.holdMin || o.maxSteps < 1 || o.threads < 1 ||
               o.evalEvery < 0 || o.evalEpisodes < 1 || o.diagEvery < 1 || o.bufferCapacity < 1 || !(o.gradClip > 0.f) || !(o.lr > 0.f) ||
               (o.schedule != "sequential" && o.schedule != "mixed" && o.schedule != "level1" && o.schedule != "level2" && o.schedule != "level3") ||
               (o.replay != "uniform" && o.replay != "level-balanced") ||
               (o.epsSchedule != "episode" && o.epsSchedule != "decisions") ||
               (o.obsSchema != RLConfig::STATE_SCHEMA_VERSION && o.obsSchema != RLConfig::PREVIOUS_STATE_SCHEMA) ||
               !(o.epsMin >= 0.f && o.epsMin <= 1.f) || o.dangerBeta < 0.f;
    for (auto h : o.epsHorizons) bad = bad || h < 1;
    for (auto s : o.rewardScale) bad = bad || !(s > 0.f);
    bad = bad || o.levelWeights[0] + o.levelWeights[1] + o.levelWeights[2] == 0;
    if (bad) { std::cerr << "Invalid option value\n"; return false; }
    if (o.nativeOut.empty()) {
        o.nativeOut = o.out;
        const auto dot = o.nativeOut.rfind('.');
        if (dot != std::string::npos) o.nativeOut.resize(dot);
        o.nativeOut += ".bin";
    }
    return true;
}

struct Agg { double sum = 0, max = 0; long n = 0;
    void add(double v) { sum += v; max = std::max(max, std::abs(v)); ++n; }
    double mean() const { return n ? sum / n : 0.0; } };

int levelFor(const Options& o, int ep, Rng& rng) {
    if (o.schedule == "mixed") {
        const unsigned total = o.levelWeights[0] + o.levelWeights[1] + o.levelWeights[2];   // 1:1:1 draws exactly as before
        const unsigned r = rng.below(total);
        return r < o.levelWeights[0] ? 1 : (r < o.levelWeights[0] + o.levelWeights[1] ? 2 : 3);
    }
    if (o.schedule.rfind("level", 0) == 0) return o.schedule.back() - '0';
    const int p1 = static_cast<int>(o.episodes * RLConfig::PHASE1_FRACTION);
    const int p2 = static_cast<int>(o.episodes * RLConfig::PHASE2_FRACTION);
    return ep < p1 ? 1 : (ep < p2 ? 2 : 3);
}

double quantile(std::vector<float>& v, double q) {   // reorders v
    if (v.empty()) return 0.0;
    const std::size_t k = static_cast<std::size_t>(std::min<double>(v.size() - 1, std::floor(q * (v.size() - 1) + 0.5)));
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
    return v[k];
}

// Statistics of one diagnostics window (a fixed number of gradient updates), kept per level.
struct LevelWindow {
    long n = 0;
    double sumQ = 0, sumT = 0, sumR = 0, sumMse = 0;
    std::vector<float> q, t, absTd;
    double gradSum = 0; long gradN = 0;
    void clear() { *this = LevelWindow{}; }
};

struct Validation {
    std::array<double, 3> dqnMean{}, dqnStd{}, heurMean{}, heurStd{}, diffMean{}, diffSe{}, norm{}, tstat{};
    std::array<double, 3> dqnFrames{}, heurFrames{}, dqnTres{}, heurTres{}, completed{};
    double score = 0;   // min over levels of norm
};

// Greedy policy of the live network, through the native engine that will actually be deployed.
class NativeSnapshot {
public:
    void update(const DQNAgent& agent) { m_model.set_parameters(agent.native_parameters(), agent.schema()); }
    NativePolicy policy() const { return NativePolicy(m_model); }
private:
    NativeDQN m_model;
};

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse(argc, argv, opt)) return EXIT_FAILURE;

    try {
        torch::set_num_threads(opt.threads);
        torch::set_num_interop_threads(1);
    } catch (...) { /* already set */ }

    try {
        namespace fs = std::filesystem;
        const MaskLibrary masks = loadMaskLibrary(opt.assets);   // PNG decode only: no window, no GL, no display

        if (opt.seed == opt.valSeed) { std::cerr << "--seed must differ from --val-seed (training and validation episodes must not overlap)\n"; return EXIT_FAILURE; }
        if (opt.seed == RLConfig::TEST_SEED || opt.valSeed == RLConfig::TEST_SEED) { std::cerr << "the held-out test seed may not be used for training or validation\n"; return EXIT_FAILURE; }

        // Never write over a protected baseline model, and never over a file of another schema.
        const std::string stem = [&] { std::string s = opt.out; const auto d = s.rfind('.'); if (d != std::string::npos) s.resize(d); return s; }();
        const std::string finalPt = stem + "_final.pt", finalBin = stem + "_final.bin";
        for (const std::string& p : {opt.out, opt.nativeOut, finalPt, finalBin}) {
            if (RLConfig::isProtectedModelName(p)) {
                std::cerr << "Refusing to train into " << p << ": it is a protected baseline model (original / schema 2). Choose another --out.\n";
                return EXIT_FAILURE;
            }
            const bool isPt = p.size() > 3 && p.compare(p.size() - 3, 3, ".pt") == 0;
            const int s = isPt ? DQNAgent::checkpoint_schema(p) : NativeDQN::peek_state_schema(p);
            if (fs::exists(p) && s != -1 && s != static_cast<int>(opt.obsSchema)) {
                std::cerr << "Refusing to train into " << p << ": it holds state schema " << s
                          << " (this run writes schema " << opt.obsSchema << "). Choose another --out.\n";
                return EXIT_FAILURE;
            }
        }

        const bool balanced = opt.replay == "level-balanced";
        const bool validate = opt.evalEvery > 0;
        std::ofstream trainLog, valLog, diagLog, batchLog;
        if (!opt.logDir.empty()) {
            fs::create_directories(opt.logDir);
            trainLog.open(opt.logDir + "/training_log.csv");
            valLog.open(opt.logDir + "/validation_log.csv");
            diagLog.open(opt.logDir + "/diag_log.csv");
            trainLog << "episode,level,env_seed,frames,decisions,reward,terminated,truncated,end_reason,treasures,score,epsilon,buffer,"
                        "updates,mean_loss,mean_q,max_abs_q,mean_target,max_abs_target,mean_abs_td,max_abs_td,mean_grad_norm,max_grad_norm,"
                        "seconds";
            for (int a = 0; a < kActionCount; ++a) trainLog << ",act" << a;
            trainLog << ",shaping_sum,stored_return,mean_clipped_grad_norm,clip_fraction"
                        ",eps_l1,eps_l2,eps_l3,dec_l1,dec_l2,dec_l3,buf_l1,buf_l2,buf_l3,batch_l1,batch_l2,batch_l3\n";
            valLog << "episode,level,episodes,score,best,dqn_reward,dqn_std,heur_reward,heur_std,diff_mean,diff_se,norm_improvement,t_stat,"
                      "dqn_frames,heur_frames,dqn_treasures,heur_treasures,dqn_completed\n";
            diagLog << "update,frame,level,samples,q_mean,q_p50,q_p99,q_max_abs,target_mean,target_p50,target_p99,target_max_abs,stored_return_mean,"
                       "td_abs_mean,td_abs_p50,td_abs_p90,td_abs_p99,td_abs_max,mse,level_grad_norm_mean,"
                       "grad_norm_mean,grad_norm_p50,grad_norm_max,clipped_grad_norm_mean,clip_fraction\n";
            if (opt.batchLog) { batchLog.open(opt.logDir + "/batches.csv"); batchLog << "update,frame,level1,level2,level3\n"; }
        }
        if (!opt.ckptDir.empty()) fs::create_directories(opt.ckptDir);

        DQNAgent::Options ao;
        ao.seed = opt.seed;
        ao.loss = opt.loss;
        ao.schema = opt.obsSchema;
        ao.gradClip = opt.gradClip;
        ao.lr = opt.lr;
        ao.doubleDqn = opt.doubleDqn;
        DQNAgent agent(ao);

        // Replay: one shared uniform buffer (old) or one buffer per level with balanced sampling.
        std::unique_ptr<ReplayBuffer> sharedBuffer;
        std::unique_ptr<LevelBalancedReplay> levelReplay;
        if (balanced) levelReplay = std::make_unique<LevelBalancedReplay>(static_cast<std::size_t>(opt.bufferCapacity), deriveSeed(opt.seed, 2));
        else          sharedBuffer = std::make_unique<ReplayBuffer>(static_cast<std::size_t>(opt.bufferCapacity), deriveSeed(opt.seed, 2));
        Batch batch;
        ActionHolder holder(opt.holdMin, opt.holdMax, deriveSeed(opt.seed, 3));
        std::vector<std::unique_ptr<HoldRecorder>> recorders;   // index = level - 1
        for (int l = 1; l <= 3; ++l)
            recorders.push_back(std::make_unique<HoldRecorder>(balanced ? levelReplay->buffer(l) : *sharedBuffer, holder, RLConfig::GAMMA));
        Rng scheduleRng(deriveSeed(opt.seed, 4));

        // Exploration: epsilon schedule + independent random streams.
        EpsilonSchedule eps(opt.epsSchedule == "episode" ? EpsilonMode::Episode : EpsilonMode::Decisions,
                            RLConfig::EPS_START, opt.epsMin, opt.epsHorizons);
        Rng legacyExploreRng(deriveSeed(opt.seed, 1));      // the single stream of the old trainer
        std::array<Rng, 3> levelExploreRng{Rng(deriveSeed(opt.seed, 11)), Rng(deriveSeed(opt.seed, 12)), Rng(deriveSeed(opt.seed, 13))};
        std::array<std::int64_t, 3> decisionsByLevel{};

        RewardTransform rt;
        rt.scale = opt.rewardScale;
        rt.dangerBeta = opt.dangerBeta;

        std::vector<std::unique_ptr<Simulation>> sims;
        for (int l = 1; l <= 3; ++l)
            sims.push_back(std::make_unique<Simulation>(masks, gameplayConfig(static_cast<LevelId>(l), opt.maxSteps, opt.idleTimeout)));

        // Validation references: the heuristic on the validation seeds, computed once.
        std::array<std::vector<double>, 3> heurReward;
        std::array<double, 3> heurFrames{}, heurTres{}, heurStd{}, heurMeanR{};
        auto validationConfig = [&](int l) {
            EpisodeConfig ec;
            ec.level = static_cast<LevelId>(l);
            ec.holdMin = opt.holdMin; ec.holdMax = opt.holdMax; ec.maxSteps = opt.maxSteps; ec.idleTimeout = opt.idleTimeout;
            return ec;
        };
        if (validate) {
            for (int l = 1; l <= 3; ++l) {
                HeuristicPolicy h;
                double fr = 0, tr = 0;
                for (int k = 0; k < opt.evalEpisodes; ++k) {
                    const EpisodeStats s = runEpisode(masks, validationConfig(l), h, episodeSeed(opt.valSeed, l, k));
                    heurReward[static_cast<std::size_t>(l - 1)].push_back(s.reward);
                    fr += s.frames; tr += s.treasures;
                }
                const auto& v = heurReward[static_cast<std::size_t>(l - 1)];
                const double m = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
                double var = 0; for (double x : v) var += (x - m) * (x - m);
                heurMeanR[static_cast<std::size_t>(l - 1)] = m;
                heurStd[static_cast<std::size_t>(l - 1)] = v.size() > 1 ? std::sqrt(var / (v.size() - 1)) : 0.0;
                heurFrames[static_cast<std::size_t>(l - 1)] = fr / opt.evalEpisodes;
                heurTres[static_cast<std::size_t>(l - 1)] = tr / opt.evalEpisodes;
            }
        }
        NativeSnapshot snapshot;
        auto runValidation = [&]() {
            Validation v;
            snapshot.update(agent);
            NativePolicy pol = snapshot.policy();
            double worst = 1e300;
            for (int l = 1; l <= 3; ++l) {
                const std::size_t li = static_cast<std::size_t>(l - 1);
                std::vector<double> d, r;
                double fr = 0, tr = 0; int done = 0;
                for (int k = 0; k < opt.evalEpisodes; ++k) {
                    const EpisodeStats s = runEpisode(masks, validationConfig(l), pol, episodeSeed(opt.valSeed, l, k));
                    r.push_back(s.reward);
                    d.push_back(s.reward - heurReward[li][static_cast<std::size_t>(k)]);
                    fr += s.frames; tr += s.treasures; done += s.truncated;
                }
                const double n = opt.evalEpisodes;
                const double mr = std::accumulate(r.begin(), r.end(), 0.0) / n, md = std::accumulate(d.begin(), d.end(), 0.0) / n;
                double vr = 0, vd = 0;
                for (double x : r) vr += (x - mr) * (x - mr);
                for (double x : d) vd += (x - md) * (x - md);
                v.dqnMean[li] = mr; v.dqnStd[li] = n > 1 ? std::sqrt(vr / (n - 1)) : 0.0;
                v.heurMean[li] = heurMeanR[li]; v.heurStd[li] = heurStd[li];
                v.diffMean[li] = md; v.diffSe[li] = n > 1 ? std::sqrt(vd / (n - 1) / n) : 0.0;
                v.norm[li] = md / std::max(heurStd[li], 1e-6);
                v.tstat[li] = v.diffSe[li] > 0 ? md / v.diffSe[li] : 0.0;
                v.dqnFrames[li] = fr / n; v.heurFrames[li] = heurFrames[li]; v.dqnTres[li] = tr / n; v.heurTres[li] = heurTres[li];
                v.completed[li] = done / n;
                worst = std::min(worst, v.norm[li]);
            }
            v.score = worst;
            return v;
        };

        std::cout << "[train] headless | episodes " << opt.episodes << " | seed " << opt.seed << " | schedule " << opt.schedule << (opt.schedule == "mixed" ? " (weights " + std::to_string(opt.levelWeights[0]) + ":" + std::to_string(opt.levelWeights[1]) + ":" + std::to_string(opt.levelWeights[2]) + ")" : "")
                  << " | hold " << opt.holdMin << "-" << opt.holdMax << " | loss " << (opt.loss == LossKind::Huber ? "huber" : "mse")
                  << " | gamma/frame " << RLConfig::GAMMA << " | max steps " << opt.maxSteps << " | idle timeout " << (opt.idleTimeout ? "ON" : "off")
                  << " | state schema " << opt.obsSchema << " | threads " << opt.threads << "\n"
                  << "        replay " << opt.replay << " (capacity " << opt.bufferCapacity << (balanced ? " per level" : " shared") << ")"
                  << " | epsilon " << opt.epsSchedule << " (min " << opt.epsMin;
        if (opt.epsSchedule == "decisions") std::cout << ", horizons " << opt.epsHorizons[0] << "/" << opt.epsHorizons[1] << "/" << opt.epsHorizons[2];
        std::cout << ") | L1 danger beta " << opt.dangerBeta << " | reward scale " << opt.rewardScale[0] << "/" << opt.rewardScale[1] << "/" << opt.rewardScale[2]
                  << " | grad clip " << opt.gradClip << " | lr " << opt.lr << " | " << (opt.doubleDqn ? "Double DQN" : "DQN") << "\n";

        long globalFrame = 0, totalUpdates = 0;
        const auto t0 = Clock::now();
        double bestScore = -1e300; int bestEpisode = 0; Validation bestVal;
        std::array<LevelWindow, 3> window;
        std::vector<float> windowGrad, windowGradClipped;
        long windowStartUpdate = 0, windowClipped = 0;
        std::array<std::uint64_t, 3> batchSamples{};      // all training batches, per level
        std::uint64_t batchesDrawn = 0;
        LearnDiag diag;
        const int gradDiagEvery = 50;

        auto flushWindow = [&](bool force) {
            if (!diagLog) { for (auto& w : window) w.clear(); windowGrad.clear(); windowGradClipped.clear(); windowClipped = 0; windowStartUpdate = totalUpdates; return; }
            if (!force && totalUpdates - windowStartUpdate < opt.diagEvery) return;
            if (totalUpdates == windowStartUpdate) return;
            std::vector<float> g = windowGrad, gc = windowGradClipped;
            const double gMean = g.empty() ? 0.0 : std::accumulate(g.begin(), g.end(), 0.0) / g.size();
            const double gcMean = gc.empty() ? 0.0 : std::accumulate(gc.begin(), gc.end(), 0.0) / gc.size();
            const double gMed = quantile(g, 0.5), gMax = g.empty() ? 0.0 : *std::max_element(g.begin(), g.end());
            const double clipFrac = g.empty() ? 0.0 : static_cast<double>(windowClipped) / g.size();
            for (int l = 0; l < 3; ++l) {
                LevelWindow& w = window[static_cast<std::size_t>(l)];
                if (w.n == 0) continue;
                const double n = static_cast<double>(w.n);
                auto maxAbs = [](const std::vector<float>& v) { double m = 0; for (float x : v) m = std::max(m, std::abs(static_cast<double>(x))); return m; };
                const double qMax = maxAbs(w.q), tMax = maxAbs(w.t);
                std::vector<float> tdv = w.absTd, qv = w.q, tv = w.t;
                const double tdMax = tdv.empty() ? 0.0 : *std::max_element(tdv.begin(), tdv.end());
                diagLog << totalUpdates << ',' << globalFrame << ',' << l + 1 << ',' << w.n << ',' << w.sumQ / n << ',' << quantile(qv, 0.5) << ','
                        << quantile(qv, 0.99) << ',' << qMax << ',' << w.sumT / n << ',' << quantile(tv, 0.5) << ',' << quantile(tv, 0.99) << ',' << tMax << ','
                        << w.sumR / n << ',' << std::accumulate(w.absTd.begin(), w.absTd.end(), 0.0) / n << ',' << quantile(tdv, 0.5) << ','
                        << quantile(tdv, 0.9) << ',' << quantile(tdv, 0.99) << ',' << tdMax << ',' << w.sumMse / n << ','
                        << (w.gradN ? w.gradSum / w.gradN : std::nan("")) << ',' << gMean << ',' << gMed << ',' << gMax << ',' << gcMean << ',' << clipFrac << '\n';
            }
            for (auto& w : window) w.clear();
            windowGrad.clear(); windowGradClipped.clear(); windowClipped = 0; windowStartUpdate = totalUpdates;
        };

        for (int ep = 0; ep < opt.episodes; ++ep) {
            const auto te = Clock::now();
            const int level = levelFor(opt, ep, scheduleRng);
            const std::size_t li = static_cast<std::size_t>(level - 1);
            Simulation& sim = *sims[li];
            const std::uint64_t epSeed = episodeSeed(opt.seed, level, ep);

            Agg loss, q, tgt, td, gn, gnc;
            long updates = 0, clippedUpdates = 0;
            std::array<std::uint64_t, 3> epBatch{};

            auto choose = [&](const float* o) {
                const float e = eps.epsilon(level, decisionsByLevel[li]);
                ++decisionsByLevel[li];
                Rng& rng = opt.epsSchedule == "episode" ? legacyExploreRng : levelExploreRng[li];
                return agent.choose_action(o, e, rng);
            };
            auto afterFrame = [&](const StepResult&) {
                ++globalFrame;
                if (globalFrame % RLConfig::LEARN_EVERY != 0) return;
                std::array<std::size_t, 3> counts{};
                if (balanced) {
                    const unsigned required = opt.schedule == "mixed" ? 0x7u : (1u << li);
                    if (!levelReplay->canSample(RLConfig::BATCH_SIZE, required, RLConfig::WARMUP_EXP)) return;
                    counts = levelReplay->sample(RLConfig::BATCH_SIZE, batch);
                } else {
                    if (!sharedBuffer->canSample(RLConfig::WARMUP_EXP)) return;
                    sharedBuffer->sample(RLConfig::BATCH_SIZE, batch);
                    for (std::size_t i = 0; i < batch.n; ++i) ++counts[static_cast<std::size_t>(batch.levels[i] - 1)];
                }
                diag.perLevelGrad = (totalUpdates % gradDiagEvery == 0);
                const LearnStats s = agent.learn(batch, &diag);
                ++updates; ++totalUpdates; ++batchesDrawn;
                for (int l = 0; l < 3; ++l) { batchSamples[static_cast<std::size_t>(l)] += counts[static_cast<std::size_t>(l)]; epBatch[static_cast<std::size_t>(l)] += counts[static_cast<std::size_t>(l)]; }
                if (batchLog) batchLog << totalUpdates << ',' << globalFrame << ',' << counts[0] << ',' << counts[1] << ',' << counts[2] << '\n';
                loss.add(s.loss); q.add(s.meanQ); q.max = std::max(q.max, (double)s.maxAbsQ);
                tgt.add(s.meanTarget); tgt.max = std::max(tgt.max, (double)s.maxAbsTarget);
                td.add(s.meanAbsTd); td.max = std::max(td.max, (double)s.maxAbsTd);
                gn.add(s.gradNorm); gnc.add(s.gradNormClipped);
                if (s.gradNorm > opt.gradClip) { ++clippedUpdates; ++windowClipped; }
                windowGrad.push_back(s.gradNorm); windowGradClipped.push_back(s.gradNormClipped);
                for (std::size_t i = 0; i < batch.n; ++i) {
                    LevelWindow& w = window[static_cast<std::size_t>(batch.levels[i] - 1)];
                    const float qi = diag.q[i], ti = diag.target[i];
                    ++w.n; w.sumQ += qi; w.sumT += ti; w.sumR += batch.returns[i]; w.sumMse += double(ti - qi) * (ti - qi);
                    w.q.push_back(qi); w.t.push_back(ti); w.absTd.push_back(std::abs(ti - qi));
                }
                if (diag.perLevelGrad)
                    for (int l = 0; l < 3; ++l) { const float g = diag.levelGradNorm[static_cast<std::size_t>(l)];
                        if (std::isfinite(g)) { window[static_cast<std::size_t>(l)].gradSum += g; ++window[static_cast<std::size_t>(l)].gradN; } }
                flushWindow(false);
            };

            const TrainEpisodeResult r = runTrainingEpisode(sim, holder, *recorders[li], epSeed, rt, choose, afterFrame);
            eps.endEpisode();

            const double secs = std::chrono::duration<double>(Clock::now() - te).count();
            const float epsNow = eps.epsilon(level, decisionsByLevel[li]);
            if (trainLog) {
                const std::size_t bufSize = balanced ? levelReplay->totalSize() : sharedBuffer->size();
                trainLog << ep + 1 << ',' << level << ',' << envSeedOf(epSeed) << ',' << sim.tick() << ',' << r.decisions << ',' << r.rawReward << ','
                         << r.terminated << ',' << r.truncated << ','
                         << (r.reason == EndReason::Collision ? "collision" : r.reason == EndReason::IdleTimeout ? "idle_timeout"
                             : r.reason == EndReason::TimeLimit ? "time_limit" : "none") << ','
                         << r.treasures << ',' << r.score << ',' << epsNow << ',' << bufSize << ','
                         << updates << ',' << loss.mean() << ',' << q.mean() << ',' << q.max << ',' << tgt.mean() << ',' << tgt.max << ','
                         << td.mean() << ',' << td.max << ',' << gn.mean() << ',' << gn.max << ',' << secs;
                for (int a = 0; a < kActionCount; ++a) trainLog << ',' << r.actionCounts[static_cast<std::size_t>(a)];
                trainLog << ',' << r.shapingSum << ',' << r.storedReturnSum << ',' << gnc.mean() << ',' << (updates ? static_cast<double>(clippedUpdates) / updates : 0.0);
                for (int l = 1; l <= 3; ++l) trainLog << ',' << eps.epsilon(l, decisionsByLevel[static_cast<std::size_t>(l - 1)]);
                for (int l = 0; l < 3; ++l) trainLog << ',' << decisionsByLevel[static_cast<std::size_t>(l)];
                for (int l = 1; l <= 3; ++l) trainLog << ',' << (balanced ? levelReplay->size(l) : 0);
                for (int l = 0; l < 3; ++l) trainLog << ',' << epBatch[static_cast<std::size_t>(l)];
                trainLog << '\n';
            }
            if (!opt.quiet && ((ep + 1) % RLConfig::PRINT_EVERY == 0 || ep == 0 || ep + 1 == opt.episodes)) {
                std::cout << "ep " << std::setw(5) << ep + 1 << " | L" << level << " | frames " << std::setw(5) << sim.tick()
                          << " | rew " << std::setw(8) << std::fixed << std::setprecision(1) << r.rawReward
                          << " | tres " << r.treasures << " | " << (r.terminated ? "dead " : "trunc")
                          << " | eps " << std::setprecision(3) << epsNow
                          << " | loss " << std::setprecision(2) << loss.mean() << " | meanQ " << q.mean() << " | max|Q| " << q.max
                          << " | |TD| " << td.mean() << " | gnorm " << gn.mean() << std::defaultfloat << "\n";
            }

            // Validation of the FROZEN policy against the heuristic on identical seeds; keep the best checkpoint.
            if (validate && ((ep + 1) % opt.evalEvery == 0 || ep + 1 == opt.episodes)) {
                const Validation v = runValidation();
                const bool best = v.score > bestScore;
                if (best) {
                    bestScore = v.score; bestEpisode = ep + 1; bestVal = v;
                    agent.save_model(opt.out);
                    agent.export_native_model(opt.nativeOut);
                }
                if (!opt.ckptDir.empty()) {
                    std::ostringstream name; name << opt.ckptDir << "/ckpt_ep" << std::setw(5) << std::setfill('0') << ep + 1 << ".pt";
                    agent.save_model(name.str());
                }
                for (int l = 1; l <= 3; ++l) {
                    const std::size_t i = static_cast<std::size_t>(l - 1);
                    if (valLog) valLog << ep + 1 << ',' << l << ',' << opt.evalEpisodes << ',' << v.score << ',' << best << ',' << v.dqnMean[i] << ',' << v.dqnStd[i] << ','
                                       << v.heurMean[i] << ',' << v.heurStd[i] << ',' << v.diffMean[i] << ',' << v.diffSe[i] << ',' << v.norm[i] << ',' << v.tstat[i] << ','
                                       << v.dqnFrames[i] << ',' << v.heurFrames[i] << ',' << v.dqnTres[i] << ',' << v.heurTres[i] << ',' << v.completed[i] << '\n';
                    if (!opt.quiet)
                        std::cout << "   [val @ep " << ep + 1 << "] L" << l << ": reward " << std::fixed << std::setprecision(1) << v.dqnMean[i] << " vs heuristic "
                                  << v.heurMean[i] << " | paired diff " << v.diffMean[i] << " (z " << std::setprecision(2) << v.tstat[i] << ", norm " << v.norm[i]
                                  << ") | frames " << std::setprecision(0) << v.dqnFrames[i] << " | treasures " << std::setprecision(2) << v.dqnTres[i] << std::defaultfloat << "\n";
                }
                if (!opt.quiet) std::cout << "   [val @ep " << ep + 1 << "] score (weakest level) " << std::fixed << std::setprecision(3) << v.score
                                          << (best ? "  <-- best so far, checkpoint saved" : "") << std::defaultfloat << "\n";
                if (valLog) valLog.flush();
            }
            if (trainLog && (ep + 1) % 50 == 0) { trainLog.flush(); if (diagLog) diagLog.flush(); if (batchLog) batchLog.flush(); }
        }
        flushWindow(true);

        const double total = std::chrono::duration<double>(Clock::now() - t0).count();
        std::cout << "[train] done: " << opt.episodes << " episodes, " << globalFrame << " frames, " << totalUpdates << " updates in " << std::fixed << std::setprecision(1)
                  << total << " s (" << std::setprecision(0) << globalFrame / total << " frames/s, " << std::setprecision(2)
                  << opt.episodes / total << " episodes/s)" << std::defaultfloat << "\n";
        {
            const double all = static_cast<double>(batchSamples[0] + batchSamples[1] + batchSamples[2]);
            std::cout << "[train] training batches: " << batchesDrawn << " | samples drawn per level L1/L2/L3 = " << std::fixed << std::setprecision(1)
                      << (all ? 100.0 * batchSamples[0] / all : 0.0) << "% / " << (all ? 100.0 * batchSamples[1] / all : 0.0) << "% / "
                      << (all ? 100.0 * batchSamples[2] / all : 0.0) << "%" << std::defaultfloat << "\n";
        }

        // Final-episode model (reference), best-validation model (the deliverable).
        if (validate) {
            agent.save_model(finalPt);
            agent.export_native_model(finalBin);
            std::cout << "[train] best validation checkpoint: episode " << bestEpisode << ", weakest-level score " << std::fixed << std::setprecision(3) << bestScore
                      << std::defaultfloat << " -> " << opt.out << " / " << opt.nativeOut << "\n[train] final-episode model: " << finalPt << " / " << finalBin << "\n";
        } else {
            agent.save_model(opt.out);
            agent.export_native_model(opt.nativeOut);
            bestEpisode = opt.episodes;
            std::cout << "[train] validation off: the final-episode model is written to " << opt.out << "\n";
        }
        std::cout << "[train] native model exported to: " << opt.nativeOut << " (state schema " << opt.obsSchema << ")\n";

        // Replay contents and stored-return distribution per level (reward-scale diagnostics).
        if (!opt.logDir.empty()) {
            std::ofstream rs(opt.logDir + "/replay_summary.csv");
            rs << "level,capacity,size,pushed,return_mean,return_std,return_p01,return_p50,return_p99,return_min,return_max,duration_mean,terminal_fraction\n";
            for (int l = 1; l <= 3; ++l) {
                // Uniform mode: split the shared buffer by the level one-hot of each stored state.
                std::vector<float> rets; double dur = 0, term = 0;
                std::size_t cap = 0, size = 0; std::uint64_t pushed = 0;
                auto scan = [&](const ReplayBuffer& b, bool filter) {
                    for (std::size_t s = 0; s < b.size(); ++s) {
                        if (filter && levelOfState(b.stateAt(s)) != l) continue;
                        rets.push_back(b.returnAt(s)); dur += b.durationAt(s); term += b.terminatedAt(s) ? 1.0 : 0.0;
                    }
                };
                if (balanced) { scan(levelReplay->buffer(l), false); cap = levelReplay->capacity(l); size = levelReplay->size(l); pushed = levelReplay->totalPushed(l); }
                else { scan(*sharedBuffer, true); cap = sharedBuffer->capacity(); size = rets.size(); pushed = sharedBuffer->totalPushed(); }
                const double n = static_cast<double>(rets.size());
                const double mean = n ? std::accumulate(rets.begin(), rets.end(), 0.0) / n : 0.0;
                double var = 0; for (float x : rets) var += (x - mean) * (x - mean);
                std::vector<float> c = rets;
                const double mn = c.empty() ? 0 : *std::min_element(c.begin(), c.end()), mx = c.empty() ? 0 : *std::max_element(c.begin(), c.end());
                rs << l << ',' << cap << ',' << size << ',' << pushed << ',' << mean << ',' << (n > 1 ? std::sqrt(var / (n - 1)) : 0.0) << ',' << quantile(c, 0.01) << ','
                   << quantile(c, 0.5) << ',' << quantile(c, 0.99) << ',' << mn << ',' << mx << ',' << (n ? dur / n : 0.0) << ',' << (n ? term / n : 0.0) << '\n';
            }
            std::ofstream sm(opt.logDir + "/run_summary.csv");
            const double all = static_cast<double>(batchSamples[0] + batchSamples[1] + batchSamples[2]);
            sm << "key,value\n";
            sm << "command_line,\"" << opt.commandLine << "\"\n";
            sm << "seed," << opt.seed << "\nepisodes," << opt.episodes << "\nframes," << globalFrame << "\nupdates," << totalUpdates << "\nseconds," << total << '\n';
            sm << "best_episode," << bestEpisode << "\nbest_score," << (validate ? bestScore : 0.0) << '\n';
            for (int l = 0; l < 3; ++l) sm << "best_norm_improvement_L" << l + 1 << ',' << bestVal.norm[static_cast<std::size_t>(l)] << '\n';
            for (int l = 0; l < 3; ++l) sm << "batch_fraction_L" << l + 1 << ',' << (all ? batchSamples[static_cast<std::size_t>(l)] / all : 0.0) << '\n';
            for (int l = 0; l < 3; ++l) sm << "decisions_L" << l + 1 << ',' << decisionsByLevel[static_cast<std::size_t>(l)] << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << "err " << e.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
