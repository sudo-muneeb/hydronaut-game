// ─── test_execution_paths ─────────────────────────────────────────────────────
// The same environment seed and the same actions must give the same trajectory in every way
// the game is run, on the REAL sprites (PNG decode only, no display). Run from the repository root.
//
//   evaluation / validation   runEpisode()          (evaluate_hydronaut, train_hydronaut validation)
//   training                  runTrainingEpisode()  (train_hydronaut)
//   AI playback               the play_hydronaut loop: decide, hold k frames, step
//   human game                GameSession: one Simulation::step(action) per 1/60 s tick
//
// and every path builds its SimConfig with gameplayConfig(), so they share the rules, in particular
// "no idle timeout unless explicitly requested". The CLI-level check (play_hydronaut vs
// evaluate_hydronaut) is the CTest case PlayMatchesEvaluate.
//
// It also checks what the training-only reward transform may and may not do: it changes the STORED
// reward, never the environment, and the level-1 danger shaping is exactly potential-based
// (telescopes to beta * (D(s) - gamma^k D(s'))) and bounded.
#include "Episode.hpp"
#include "MaskLoader.hpp"
#include "Policies.hpp"
#include "ReplayBuffer.hpp"
#include "SemiMdp.hpp"
#include "TestUtil.hpp"
#include "TrainEpisode.hpp"

#include <cmath>
#include <memory>

namespace {
const MaskLibrary& masks() { static const MaskLibrary m = loadMaskLibrary("."); return m; }
constexpr int IDLE = encodeAction(4, false, false);

std::unique_ptr<IPolicy> makePolicy(int kind) {
    if (kind == 0) return std::make_unique<RandomPolicy>();
    return std::make_unique<HeuristicPolicy>();
}

struct Trace { std::vector<std::uint64_t> hashes; std::vector<int> actions; double reward = 0; int frames = 0; bool terminated = false, truncated = false; };

Trace viaEvaluation(int level, int maxSteps, int kind, std::uint64_t epSeed) {
    Trace t; auto pol = makePolicy(kind);
    EpisodeConfig ec; ec.level = static_cast<LevelId>(level); ec.maxSteps = maxSteps;
    ec.stateTrace = &t.hashes; ec.actionTrace = &t.actions;
    const EpisodeStats s = runEpisode(masks(), ec, *pol, epSeed);
    t.reward = s.reward; t.frames = s.frames; t.terminated = s.terminated; t.truncated = s.truncated;
    return t;
}

Trace viaTraining(int level, int maxSteps, int kind, std::uint64_t epSeed, const RewardTransform& rt = {}) {
    Trace t; auto pol = makePolicy(kind);
    Simulation sim(masks(), gameplayConfig(static_cast<LevelId>(level), maxSteps));
    ReplayBuffer buf(20000, 1);
    ActionHolder holder(RLConfig::HOLD_MIN, RLConfig::HOLD_MAX, 99);
    HoldRecorder rec(buf, holder);
    pol->reset(policySeedOf(epSeed));
    const TrainEpisodeResult r = runTrainingEpisode(sim, holder, rec, epSeed, rt,
        [&](const float* o) { return pol->act(o); }, [](const StepResult&) {}, &t.hashes, &t.actions);
    t.reward = r.rawReward; t.frames = r.frames; t.terminated = r.terminated; t.truncated = r.truncated;
    return t;
}

// The loop of play_hydronaut.cpp (without the window): decide, hold, step.
Trace viaPlayback(int level, int maxSteps, int kind, std::uint64_t epSeed) {
    Trace t; auto pol = makePolicy(kind);
    Simulation sim(masks(), gameplayConfig(static_cast<LevelId>(level), maxSteps, /*--idle-timeout absent*/ false));
    sim.reset(envSeedOf(epSeed));
    pol->reset(policySeedOf(epSeed));
    ActionHolder holder(RLConfig::HOLD_MIN, RLConfig::HOLD_MAX, holdSeedOf(epSeed));
    std::vector<float> obs(RLConfig::STATE_DIM);
    int action = kActionIdle;
    for (;;) {
        if (holder.needsDecision()) { sim.observe(obs.data()); action = pol->act(obs.data()); holder.startHold(); }
        const StepResult r = sim.step(action);
        holder.consumeFrame();
        t.hashes.push_back(sim.stateHash()); t.actions.push_back(action);
        t.reward += r.reward; ++t.frames;
        if (r.done()) { t.terminated = r.terminated; t.truncated = r.truncated; break; }
    }
    return t;
}

// The human game: the keyboard supplies one action per tick; here that stream is replayed.
Trace viaHumanLoop(int level, const std::vector<int>& actions, std::uint64_t epSeed) {
    Trace t;
    Simulation sim(masks(), gameplayConfig(static_cast<LevelId>(level)));      // GameSession: no time limit, no idle timeout
    sim.reset(envSeedOf(epSeed));
    for (int a : actions) {
        const StepResult r = sim.step(a);
        t.hashes.push_back(sim.stateHash()); t.actions.push_back(a);
        t.reward += r.reward; ++t.frames;
        if (r.done()) { t.terminated = r.terminated; break; }
    }
    return t;
}

void testAllPathsGiveTheSameTrajectory() {
    int compared = 0;
    for (int level = 1; level <= 3; ++level)
        for (int kind = 0; kind < 2; ++kind)
            for (int k = 0; k < 3; ++k) {
                const std::uint64_t es = episodeSeed(2024, level, k);
                const Trace ev = viaEvaluation(level, 1500, kind, es);
                const Trace tr = viaTraining(level, 1500, kind, es);
                const Trace pl = viaPlayback(level, 1500, kind, es);
                CHECK(ev.frames > 10);
                CHECK(ev.hashes == tr.hashes && ev.actions == tr.actions);
                CHECK(ev.hashes == pl.hashes && ev.actions == pl.actions);
                CHECK(ev.reward == tr.reward && ev.reward == pl.reward);
                CHECK(ev.frames == tr.frames && ev.terminated == tr.terminated && ev.truncated == tr.truncated);
                // the human loop has no time limit; it must follow the others tick by tick for as long as they run
                const Trace hu = viaHumanLoop(level, ev.actions, es);
                CHECK(hu.hashes == ev.hashes);
                CHECK(hu.reward == ev.reward && hu.terminated == ev.terminated);
                ++compared;
            }
    CHECK(compared == 18);
}

// No idle timeout anywhere unless it is asked for explicitly.
void testIdleTimeoutIsOffEverywhereByDefault() {
    const EpisodeConfig defaults;
    CHECK(!defaults.idleTimeout && !SimConfig{}.idleTimeout && !gameplayConfig(LevelId::Level2).idleTimeout);
    CHECK(gameplayConfig(LevelId::Level2).maxSteps == 0);
    // find a level-2 seed where a player that never moves survives past the idle limit
    int found = 0;
    for (std::uint64_t seed = 1; seed <= 200 && found < 3; ++seed) {
        Simulation withRule(masks(), gameplayConfig(LevelId::Level2, 1000, true));
        withRule.reset(seed);
        StepResult r; int t = 0;
        while (t < 1000) { r = withRule.step(IDLE); ++t; if (r.done()) break; }
        if (!(r.terminated && r.reason == EndReason::IdleTimeout)) continue;       // died to an obstacle first
        ++found;
        const int ruleFrames = t;
        CHECK(ruleFrames > IDLE_TIMEOUT_FRAMES && ruleFrames < IDLE_TIMEOUT_FRAMES + 20);
        // the default (official) rules: the same seed and the same idle actions do NOT end at the idle limit
        Simulation official(masks(), gameplayConfig(LevelId::Level2, 1000));
        official.reset(seed);
        bool endedByIdle = false; int frames = 0;
        for (; frames < ruleFrames + 150; ++frames) { const StepResult s = official.step(IDLE); if (s.done()) { endedByIdle = s.reason == EndReason::IdleTimeout; break; } }
        CHECK(!endedByIdle);
        CHECK(frames > ruleFrames || official.tick() > ruleFrames);
    }
    CHECK_MSG(found >= 1, "no seed found where an idle submarine survives to the idle limit");
    // the training and evaluation tools expose it as the explicit option only
    EpisodeConfig ec; ec.level = LevelId::Level2; ec.maxSteps = 800; ec.idleTimeout = true;
    struct IdlePolicy final : IPolicy { const char* name() const override { return "idle"; } int act(const float*) override { return IDLE; } } idle;
    int idleEnded = 0, officialIdleEnded = 0;
    for (int k = 0; k < 40; ++k) {
        EpisodeConfig off = ec; off.idleTimeout = false;
        idleEnded += runEpisode(masks(), ec, idle, episodeSeed(7, 2, k)).reason == EndReason::IdleTimeout;
        officialIdleEnded += runEpisode(masks(), off, idle, episodeSeed(7, 2, k)).reason == EndReason::IdleTimeout;
    }
    CHECK(idleEnded > 0 && officialIdleEnded == 0);
}

// The reward transform changes only what is stored for learning.
void testRewardTransformNeverChangesTheEnvironment() {
    RewardTransform rt;
    rt.scale = {0.5f, 0.1f, 0.1f};
    rt.dangerBeta = 6.f;
    for (int level = 1; level <= 3; ++level) {
        const std::uint64_t es = episodeSeed(55, level, 1);
        const Trace plain = viaTraining(level, 1200, 1, es);
        const Trace odd   = viaTraining(level, 1200, 1, es, rt);
        CHECK(plain.hashes == odd.hashes && plain.actions == odd.actions);
        CHECK(plain.reward == odd.reward);                       // the REPORTED reward is the raw environment reward
        const Trace ev = viaEvaluation(level, 1200, 1, es);
        CHECK(ev.hashes == plain.hashes && ev.reward == plain.reward);
    }
}

// Runs a training episode with a given transform and returns the stored transitions.
struct Stored { std::vector<float> ret; std::vector<int> dur; std::vector<bool> term; std::vector<int> act; std::vector<std::vector<float>> start;
                std::vector<int> actionTrace; TrainEpisodeResult res; };
Stored store(int level, int maxSteps, std::uint64_t es, const RewardTransform& rt, int policyKind = 1) {
    Stored s; auto pol = makePolicy(policyKind);
    Simulation sim(masks(), gameplayConfig(static_cast<LevelId>(level), maxSteps));
    ReplayBuffer buf(20000, 1); ActionHolder holder(RLConfig::HOLD_MIN, RLConfig::HOLD_MAX, 1); HoldRecorder rec(buf, holder);
    pol->reset(policySeedOf(es));
    s.res = runTrainingEpisode(sim, holder, rec, es, rt, [&](const float* o) { return pol->act(o); }, [](const StepResult&) {}, nullptr, &s.actionTrace);
    for (std::size_t i = 0; i < buf.size(); ++i) {
        s.ret.push_back(buf.returnAt(i)); s.dur.push_back(buf.durationAt(i)); s.term.push_back(buf.terminatedAt(i)); s.act.push_back(buf.actionAt(i));
    }
    return s;
}

void testRewardScalingIsALinearScaleOfTheStoredReturn() {
    for (int level = 1; level <= 3; ++level) {
        RewardTransform one, scaled; scaled.scale = {0.25f, 0.1f, 0.05f};
        const std::uint64_t es = episodeSeed(3, level, 0);
        const Stored a = store(level, 900, es, one), b = store(level, 900, es, scaled);
        CHECK(a.ret.size() == b.ret.size() && a.dur == b.dur && a.term == b.term && a.act == b.act);
        const float f = scaled.scale[static_cast<std::size_t>(level - 1)];
        for (std::size_t i = 0; i < a.ret.size(); ++i) CHECK_NEAR(b.ret[i], a.ret[i] * f, 1e-5 * std::max(1.0, std::abs(double(a.ret[i]))));
        // reported (raw) reward and episode outcome are untouched
        CHECK(a.res.rawReward == b.res.rawReward && a.res.frames == b.res.frames && a.res.terminated == b.res.terminated);
    }
}

// Potential-based shaping, checked transition by transition against an independent replay of the
// episode:  R_shaped - R_plain = beta * (D(s_t) - gamma^k * D(s_{t+k})),  D(terminal) = 0.
void testDangerShapingIsPotentialBasedAndBounded() {
    const float beta = 5.f, gamma = RLConfig::GAMMA;
    int terminalSeen = 0, truncatedSeen = 0, transitions = 0;
    for (int run = 0; run < 10; ++run) {
        const std::uint64_t es = episodeSeed(91, 1, run);
        const int maxSteps = run % 2 ? 450 : 3000;                  // heuristic episodes mostly truncate, random ones end in a collision
        RewardTransform plain, shaped; shaped.dangerBeta = beta;
        const int kind = run % 2 ? 1 : 0;                           // heuristic (survives, truncates) / random (dies)
        const Stored a = store(1, maxSteps, es, plain, kind), b = store(1, maxSteps, es, shaped, kind);
        CHECK(a.dur == b.dur && a.term == b.term && a.act == b.act);
        // independent replay of the same episode to read D(s) at every frame
        Simulation ref(masks(), gameplayConfig(LevelId::Level1, maxSteps));
        ref.reset(envSeedOf(es));
        std::vector<float> D{ref.dangerLevel()};
        for (int act : a.actionTrace) { const StepResult r = ref.step(act); D.push_back(r.terminated ? 0.f : ref.dangerLevel()); }
        std::size_t frame = 0;
        double shapingSum = 0, bound = 0;
        for (std::size_t i = 0; i < a.ret.size(); ++i) {
            const int k = a.dur[i];
            const double expected = beta * (D[frame] - std::pow(double(gamma), k) * D[frame + static_cast<std::size_t>(k)]);
            CHECK_NEAR(b.ret[i] - a.ret[i], expected, 2e-4);
            CHECK(std::abs(b.ret[i] - a.ret[i]) <= beta * 1.0001);  // |shaping| <= beta for ANY hold: bounded, cannot be farmed
            shapingSum += double(b.ret[i] - a.ret[i]) * std::pow(double(gamma), double(frame));    // discounted from the episode start
            bound = beta;
            frame += static_cast<std::size_t>(k); ++transitions;
        }
        // telescoping over the whole episode: sum_t gamma^t F_t = beta (D_0 - gamma^T D_T), |.| <= beta
        const double T = static_cast<double>(frame);
        CHECK_NEAR(shapingSum, beta * (D.front() - std::pow(double(gamma), T) * D.back()), 5e-3);
        CHECK(std::abs(shapingSum) <= bound * 1.0001);
        CHECK(b.res.maxAbsShaping <= beta * (1.f + gamma) + 1e-4f);
        if (a.term.back()) { ++terminalSeen; CHECK(D.back() == 0.f); }                  // Phi(terminal) = 0
        else ++truncatedSeen;
    }
    CHECK_MSG(terminalSeen >= 2 && truncatedSeen >= 2 && transitions > 500,
              "terminal " + std::to_string(terminalSeen) + ", truncated " + std::to_string(truncatedSeen) + ", transitions " + std::to_string(transitions));
    // beta = 0 is exactly the original reward; levels 2 and 3 are never shaped
    RewardTransform off;
    const Stored z = store(1, 800, episodeSeed(91, 1, 0), off, 0);
    RewardTransform zeroBeta; zeroBeta.dangerBeta = 0.f;
    CHECK(store(1, 800, episodeSeed(91, 1, 0), zeroBeta, 0).ret == z.ret);
    for (int level = 2; level <= 3; ++level) {
        RewardTransform on; on.dangerBeta = 9.f;
        CHECK(store(level, 800, episodeSeed(91, level, 0), on).ret == store(level, 800, episodeSeed(91, level, 0), off).ret);
    }
}
}  // namespace

int main() {
    return runTests({
        {"evaluation == training == playback == human loop (same seed, same actions)", testAllPathsGiveTheSameTrajectory},
        {"idle timeout is off everywhere unless requested",                          testIdleTimeoutIsOffEverywhereByDefault},
        {"reward transform never changes the environment or the reported reward",    testRewardTransformNeverChangesTheEnvironment},
        {"per-level reward scale = linear scale of the stored return",               testRewardScalingIsALinearScaleOfTheStoredReturn},
        {"level-1 danger shaping is potential-based and bounded",                    testDangerShapingIsPotentialBasedAndBounded},
    });
}
