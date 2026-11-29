// ─── test_rl_core ─────────────────────────────────────────────────────────────
// Torch-free tests of the learning plumbing: RNG, replay buffer, semi-Markov returns and
// targets, action holding, and how transitions are cut at episode ends.
#include "Episode.hpp"
#include "Exploration.hpp"
#include "LevelReplay.hpp"
#include "Policies.hpp"
#include "ReplayBuffer.hpp"
#include "SemiMdp.hpp"
#include "TestUtil.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <array>
#include <map>
#include <set>

namespace {
constexpr int D = RLConfig::STATE_DIM;

std::vector<float> stateFilled(float v) { return std::vector<float>(D, v); }

// ── Rng ───────────────────────────────────────────────────────────────────────
void testRng() {
    Rng a(123), b(123), c(124);
    bool same = true, differs = false;
    for (int i = 0; i < 1000; ++i) { const auto x = a.next(); same = same && x == b.next(); differs = differs || x != c.next(); }
    CHECK(same && differs);
    // pinned values: the stream is platform independent by construction
    Rng p(1);
    const std::uint32_t first = p.next();
    Rng q(1);
    CHECK(q.next() == first);
    // below(): in range, unbiased (chi-square with 10 bins, df = 9, p ~ 0.001 at 27.9)
    Rng r(5);
    int bins[10] = {};
    const int N = 200000;
    for (int i = 0; i < N; ++i) { const auto v = r.below(10); CHECK(v < 10); ++bins[v]; }
    double chi = 0;
    for (int k : bins) chi += (k - N / 10.0) * (k - N / 10.0) / (N / 10.0);
    CHECK(chi < 27.9);
    for (int i = 0; i < 1000; ++i) { const int v = r.range(4, 8); CHECK(v >= 4 && v <= 8); const float u = r.uniform01(); CHECK(u >= 0.f && u < 1.f); }
    // derived seeds are distinct and stable
    CHECK(deriveSeed(1, 0) != deriveSeed(1, 1) && deriveSeed(1, 0) == deriveSeed(1, 0) && deriveSeed(1, 0) != deriveSeed(2, 0));
}

// ── Replay buffer ─────────────────────────────────────────────────────────────
void pushN(ReplayBuffer& b, int n, int start = 0) {
    for (int i = start; i < start + n; ++i) {
        const auto s = stateFilled(static_cast<float>(i)), s2 = stateFilled(static_cast<float>(i) + 0.5f);
        b.push(s.data(), i % kActionCount, static_cast<float>(i), 1 + i % 8, i % 5 == 0, s2.data());
    }
}

void testReplayRingAndContent() {
    ReplayBuffer b(100, 1);
    pushN(b, 60);
    CHECK(b.size() == 60 && b.capacity() == 100);
    pushN(b, 100, 60);                     // overflow: oldest 60 are overwritten
    CHECK(b.size() == 100 && b.totalPushed() == 160);
    Batch batch;
    b.sample(100, batch);
    std::multiset<int> ids;
    for (std::size_t k = 0; k < batch.n; ++k) {
        const int id = static_cast<int>(batch.states[k * D]);          // state value encodes the push index
        ids.insert(id);
        CHECK(id >= 60 && id < 160);                                   // only the newest 100 survive
        CHECK(batch.nextStates[k * D] == id + 0.5f);                   // pairs stay together
        CHECK(batch.returns[k] == static_cast<float>(id));
        CHECK(batch.actions[k] == id % kActionCount);
        CHECK(batch.durations[k] == 1 + id % 8);
        CHECK(batch.terminated[k] == ((id % 5 == 0) ? 1.f : 0.f));
    }
    CHECK(std::set<int>(ids.begin(), ids.end()).size() == 100);       // sampled everything exactly once
    CHECK(throwsAs<std::runtime_error>([&] { b.sample(101, batch); }));
    CHECK(throwsAs<std::invalid_argument>([&] { const auto s = stateFilled(0); b.push(s.data(), 0, 0, 0, false, s.data()); }));
}

void testReplaySamplingWithoutReplacementAndUniform() {
    ReplayBuffer b(5000, 99);
    pushN(b, 5000);
    Batch batch;
    std::vector<int> hits(5000, 0);
    const int draws = 20000, bs = 64;
    for (int d = 0; d < draws; ++d) {
        b.sample(bs, batch);
        std::set<std::uint32_t> uniq(batch.slots.begin(), batch.slots.end());
        CHECK(uniq.size() == static_cast<std::size_t>(bs));            // no duplicates within a batch
        for (auto s : batch.slots) ++hits[s];
    }
    // every slot is expected draws*bs/5000 = 256 times; allow 6 sigma of the binomial (~ 15)
    const double expected = double(draws) * bs / 5000.0, sigma = std::sqrt(expected * (1.0 - double(bs) / 5000.0));
    int outliers = 0;
    for (int h : hits) if (std::abs(h - expected) > 6 * sigma) ++outliers;
    CHECK(outliers == 0);
    // small buffer where Floyd's collision branch is exercised: sample 10 of 12
    ReplayBuffer s(12, 3);
    pushN(s, 12);
    std::map<std::set<std::uint32_t>, int> subsets;
    for (int d = 0; d < 6600; ++d) {
        Batch bt; s.sample(10, bt);
        std::set<std::uint32_t> u(bt.slots.begin(), bt.slots.end());
        CHECK(u.size() == 10);
        ++subsets[u];
    }
    CHECK(subsets.size() == 66);                                       // C(12,10) subsets all occur
    for (const auto& kv : subsets) CHECK(kv.second > 60 && kv.second < 140);   // ~100 each
}

void testReplayReproducibleAndFast() {
    ReplayBuffer a(1000, 7), b(1000, 7), c(1000, 8);
    pushN(a, 1000); pushN(b, 1000); pushN(c, 1000);
    Batch x, y, z;
    bool same = true, differs = false;
    for (int i = 0; i < 50; ++i) { a.sample(64, x); b.sample(64, y); c.sample(64, z); same = same && x.slots == y.slots; differs = differs || x.slots != z.slots; }
    CHECK(same && differs);
    // Cost scales with the batch, not the buffer: 50k buffer must not be much slower than a 1k buffer.
    ReplayBuffer small(1000, 1), big(50000, 1);
    pushN(small, 1000); pushN(big, 50000);
    auto time = [](ReplayBuffer& r) {
        Batch bt; const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4000; ++i) r.sample(64, bt);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    const double ts = time(small), tb = time(big);
    std::cout << "  replay sample(64): 1k buffer " << ts / 4000 * 1e6 << " us, 50k buffer " << tb / 4000 * 1e6 << " us\n";
    CHECK(tb < ts * 4.0 + 0.01);    // O(batch): a 50x larger buffer is nowhere near 50x slower (cache effects only)
}

// ── Semi-MDP maths ────────────────────────────────────────────────────────────
void testReturnAndTargetFormulas() {
    const float g = RLConfig::GAMMA;
    HoldAccumulator acc(g);
    const auto s = stateFilled(0.f);
    acc.begin(s.data(), 3);
    const float r[5] = {1.f, -2.f, 0.5f, 4.f, 10.f};
    double expect = 0, p = 1;
    for (int i = 0; i < 5; ++i) { acc.addFrame(r[i]); expect += p * r[i]; p *= g; }
    CHECK(acc.frames() == 5 && acc.action() == 3);
    CHECK_NEAR(acc.discountedReturn(), expect, 1e-5);
    // k = 1 degenerates to the ordinary one-step return
    HoldAccumulator one(g); one.begin(s.data(), 0); one.addFrame(7.f);
    CHECK(one.discountedReturn() == 7.f);
    // targets
    CHECK_NEAR(bootstrapDiscount(g, 6), std::pow(g, 6), 1e-7);
    CHECK_NEAR(smdpTarget(acc.discountedReturn(), 5, false, 100.f), expect + std::pow(g, 5) * 100.0, 1e-3);
    CHECK(smdpTarget(acc.discountedReturn(), 5, true, 1e9f) == acc.discountedReturn());   // terminal: never bootstraps
    CHECK(throwsAs<std::logic_error>([&] { HoldAccumulator x; x.addFrame(1.f); }));
    // the old (wrong) rule used gamma per decision and an undiscounted sum: they differ for k > 1
    const double oldTarget = (1 - 2 + 0.5 + 4 + 10) + g * 100.0;
    CHECK(std::abs(oldTarget - smdpTarget(acc.discountedReturn(), 5, false, 100.f)) > 1.0);
}

void testActionHolder() {
    ActionHolder h(4, 8, 5), h2(4, 8, 5);
    std::map<int, int> seen;
    for (int i = 0; i < 4000; ++i) { const int a = h.startHold(), b = h2.startHold(); CHECK(a == b && a >= 4 && a <= 8); ++seen[a]; }
    CHECK(seen.size() == 5);                       // all durations 4..8 occur
    ActionHolder g(3, 3, 1);
    CHECK(g.needsDecision());
    g.startHold();
    for (int i = 0; i < 3; ++i) { CHECK(!g.needsDecision()); g.consumeFrame(); }
    CHECK(g.needsDecision());
    CHECK(throwsAs<std::invalid_argument>([] { ActionHolder bad(0, 3, 1); }));
    CHECK(throwsAs<std::invalid_argument>([] { ActionHolder bad(5, 4, 1); }));
}

// ── Transition cutting at episode ends ────────────────────────────────────────
// Drives HoldRecorder exactly like train_hydronaut with scripted rewards and ends.
struct Script { int frames; bool terminated; bool truncated; };

std::vector<std::size_t> runScript(ReplayBuffer& buf, ActionHolder& holder, const Script& sc, std::vector<float>& rewardLog) {
    HoldRecorder rec(buf, holder);
    std::vector<std::size_t> pushedAt;
    for (int f = 0; f < sc.frames; ++f) {
        if (rec.needsDecision()) { const auto s = stateFilled(static_cast<float>(f)); rec.begin(s.data(), f % kActionCount); }
        const bool last = f + 1 == sc.frames;
        const float reward = 1.f + static_cast<float>(f);
        rewardLog.push_back(reward);
        const auto next = stateFilled(static_cast<float>(f + 1));
        if (rec.onFrame(reward, next.data(), last && sc.terminated, last && sc.truncated)) pushedAt.push_back(static_cast<std::size_t>(f));
    }
    return pushedAt;
}

void testVariableDurationAndPartialHold() {
    for (const Script sc : {Script{40, true, false}, Script{37, false, true}, Script{1, true, false}, Script{23, false, true}}) {
        ReplayBuffer buf(1000, 1);
        ActionHolder holder(4, 8, 11);
        std::vector<float> rewards;
        runScript(buf, holder, sc, rewards);
        // 1. no frame is lost: durations add up to the episode length
        int total = 0;
        for (std::size_t i = 0; i < buf.size(); ++i) { total += buf.durationAt(i); CHECK(buf.durationAt(i) >= 1 && buf.durationAt(i) <= 8); }
        CHECK(total == sc.frames);
        // 2. every transition's return is the discounted sum of exactly its own frames
        int start = 0;
        for (std::size_t i = 0; i < buf.size(); ++i) {
            double expect = 0, p = 1;
            for (int k = 0; k < buf.durationAt(i); ++k) { expect += p * rewards[start + k]; p *= RLConfig::GAMMA; }
            CHECK_NEAR(buf.returnAt(i), expect, 1e-4);
            CHECK(buf.stateAt(i)[0] == static_cast<float>(start));                       // s_t
            CHECK(buf.nextStateAt(i)[0] == static_cast<float>(start + buf.durationAt(i)));   // s_{t+k}
            start += buf.durationAt(i);
        }
        // 3. only the last transition may carry the end flag; truncation is NOT terminal
        for (std::size_t i = 0; i < buf.size(); ++i) {
            const bool isLast = i + 1 == buf.size();
            CHECK(buf.terminatedAt(i) == (isLast && sc.terminated));
        }
        // 4. the final observation is stored (nothing lost, not overwritten)
        CHECK(buf.nextStateAt(buf.size() - 1)[0] == static_cast<float>(sc.frames));
    }
    // a hold that is cut short really is shorter than its drawn duration
    ReplayBuffer buf(100, 1);
    ActionHolder holder(8, 8, 1);
    std::vector<float> rw;
    runScript(buf, holder, Script{11, true, false}, rw);        // 8 + 3
    CHECK(buf.size() == 2 && buf.durationAt(0) == 8 && buf.durationAt(1) == 3 && buf.terminatedAt(1));
    // an episode ending exactly at a hold boundary yields exactly one transition for that hold
    ReplayBuffer buf2(100, 1);
    ActionHolder holder2(8, 8, 1);
    std::vector<float> rw2;
    runScript(buf2, holder2, Script{16, false, true}, rw2);
    CHECK(buf2.size() == 2 && buf2.durationAt(1) == 8 && !buf2.terminatedAt(1));
}

void testPoliciesAndEpisodeDeterminism() {
    const MaskLibrary masks = MaskLibrary::solid(180, 180);
    for (int level = 1; level <= 3; ++level) {
        EpisodeConfig ec; ec.level = static_cast<LevelId>(level); ec.maxSteps = 600;
        RandomPolicy r1, r2; HeuristicPolicy h;
        const EpisodeStats a = runEpisode(masks, ec, r1, episodeSeed(5, level, 0));
        const EpisodeStats b = runEpisode(masks, ec, r2, episodeSeed(5, level, 0));
        CHECK(a.reward == b.reward && a.frames == b.frames && a.actionCounts == b.actionCounts && a.treasures == b.treasures);
        const EpisodeStats c = runEpisode(masks, ec, r1, episodeSeed(5, level, 1));
        CHECK(a.frames != c.frames || a.reward != c.reward);
        const EpisodeStats hh = runEpisode(masks, ec, h, episodeSeed(5, level, 0));
        CHECK(hh.frames > 0 && hh.frames <= 600);
        int decided = 0; for (int n : a.actionCounts) decided += n;
        CHECK(decided == a.decisions && a.decisions >= a.frames / 8);   // holds are at most 8 frames
        CHECK(a.truncated != a.terminated);                             // exactly one way to end
    }
}

// ── Level-balanced replay ─────────────────────────────────────────────────────
// A state tagged with its level (one-hot in 0..2, like the real observation) and a unique id in slot 3.
std::vector<float> taggedState(int level, int id) {
    std::vector<float> s(D, 0.f);
    s[static_cast<std::size_t>(level - 1)] = 1.f;
    s[3] = static_cast<float>(id);
    return s;
}
void fillLevel(LevelBalancedReplay& r, int level, int n, int idBase = 0) {
    for (int i = 0; i < n; ++i) {
        const auto s = taggedState(level, idBase + i), s2 = taggedState(level, idBase + i);
        r.push(level, s.data(), i % kActionCount, static_cast<float>(level), 1 + i % 8, i % 7 == 0, s2.data());
    }
}

void testLevelBalancedBatches() {
    // Level 2 is 20x bigger than levels 1 and 3, like the real distribution of training frames.
    LevelBalancedReplay r(5000, 11);
    fillLevel(r, 1, 300); fillLevel(r, 2, 3000); fillLevel(r, 3, 400);
    CHECK(r.size(1) == 300 && r.size(2) == 3000 && r.size(3) == 400 && r.totalSize() == 3700);
    Batch b;
    std::array<long, 3> total{};
    std::array<std::size_t, 3> prev{};
    for (int i = 0; i < 300; ++i) {
        const auto planned = r.plan(64);                       // plan() predicts what sample() then does
        const auto c = r.sample(64, b);
        CHECK(planned == c);
        CHECK(c[0] + c[1] + c[2] == 64 && b.n == 64);
        for (int l = 0; l < 3; ++l) { CHECK(c[l] == 21 || c[l] == 22); total[l] += static_cast<long>(c[l]); }
        // every sample really comes from the level it is reported for, and carries its own level tag
        std::array<std::size_t, 3> seen{};
        std::array<std::set<int>, 3> ids;
        for (std::size_t k = 0; k < b.n; ++k) {
            const int lv = b.levels[k];
            CHECK(lv >= 1 && lv <= 3);
            CHECK(levelOfState(&b.states[k * D]) == lv && b.returns[k] == static_cast<float>(lv));
            ++seen[lv - 1]; ids[lv - 1].insert(static_cast<int>(b.states[k * D + 3]));
        }
        for (int l = 0; l < 3; ++l) { CHECK(seen[l] == c[l]); CHECK(ids[l].size() == c[l]); }   // no repeats inside a level
        if (i > 0) { int extraNow = 0, extraPrev = 0; for (int l = 0; l < 3; ++l) { if (c[l] == 22) extraNow = l; if (prev[l] == 22) extraPrev = l; }
                     CHECK(extraNow == (extraPrev + 1) % 3); }                                         // the +1 rotates
        prev = c;
    }
    CHECK(total[0] == 64 * 100 && total[1] == 64 * 100 && total[2] == 64 * 100);      // exactly one third each over 300 batches
    CHECK(r.batchesDrawn() == 300 && r.samplesDrawn()[0] == 6400 && r.samplesDrawn()[1] == 6400 && r.samplesDrawn()[2] == 6400);
    // For contrast, a shared uniform buffer holding the same data gives level 2 about 81 % of every batch.
    ReplayBuffer shared(5000, 3);
    for (int l = 1; l <= 3; ++l) for (int i = 0; i < (l == 1 ? 300 : l == 2 ? 3000 : 400); ++i) {
        const auto s = taggedState(l, i); shared.push(s.data(), 0, 0.f, 1, false, s.data()); }
    double l2 = 0; Batch sb;
    for (int i = 0; i < 200; ++i) { shared.sample(64, sb); for (std::size_t k = 0; k < sb.n; ++k) l2 += sb.levels[k] == 2; }
    CHECK(l2 / (200.0 * 64) > 0.75);
}

void testLevelBalancedCapacityAndWarmup() {
    // capacity is per level and independent
    LevelBalancedReplay r(50, 1);
    fillLevel(r, 1, 120); fillLevel(r, 2, 30);
    CHECK(r.size(1) == 50 && r.totalPushed(1) == 120 && r.capacity(1) == 50);
    CHECK(r.size(2) == 30 && r.totalPushed(2) == 30 && r.size(3) == 0 && r.totalPushed(3) == 0);
    // only the newest 50 of level 1 survive
    Batch b; r.sample(64, b);
    for (std::size_t k = 0; k < b.n; ++k) if (b.levels[k] == 1) CHECK(b.states[k * D + 3] >= 70.f);
    CHECK_MSG(!r.canSample(64, 0x7u, 1), "level 3 is empty, so a three-level run must not start learning yet");
    CHECK(r.canSample(64, 0x3u, 1));                       // levels 1 and 2 only
    CHECK(r.canSample(64, 0x7u, 0) == (r.totalSize() >= 64));
    // warm-up: a short level hands its share to the levels that have spare transitions; nothing is repeated
    LevelBalancedReplay w(1000, 2);
    fillLevel(w, 1, 100); fillLevel(w, 2, 5); fillLevel(w, 3, 5);
    const auto c = w.sample(64, b);
    CHECK(c[1] == 5 && c[2] == 5 && c[0] == 54 && b.n == 64);
    std::set<std::pair<int, int>> uniq;
    for (std::size_t k = 0; k < b.n; ++k) uniq.insert({b.levels[k], static_cast<int>(b.states[k * D + 3])});
    CHECK(uniq.size() == 64);
    // a single-level run (curriculum phase / diagnostics) still trains: the whole batch comes from that level
    LevelBalancedReplay one(1000, 2);
    fillLevel(one, 2, 200);
    const auto c1 = one.sample(64, b);
    CHECK(c1[0] == 0 && c1[1] == 64 && c1[2] == 0);
    // not enough data overall: refuse, do not repeat samples
    LevelBalancedReplay tiny(100, 2); fillLevel(tiny, 1, 10); fillLevel(tiny, 3, 10);
    CHECK(!tiny.canSample(64) && throwsAs<std::runtime_error>([&] { tiny.sample(64, b); }));
    CHECK(throwsAs<std::out_of_range>([&] { tiny.buffer(0); }) && throwsAs<std::out_of_range>([&] { tiny.buffer(4); }));
    // a batch size that does not divide by 3 and a very small one
    const auto c4 = r.sample(4, b);
    CHECK(c4[0] + c4[1] + c4[2] == 4 && b.n == 4);
}

void testLevelBalancedStreamsAreIndependent() {
    // same seed, same pushes => same batches
    LevelBalancedReplay a(2000, 77), a2(2000, 77), other(2000, 78);
    for (auto* r : {&a, &a2, &other}) { fillLevel(*r, 1, 500); fillLevel(*r, 2, 900); fillLevel(*r, 3, 700); }
    Batch x, y, z; bool same = true, differs = false;
    for (int i = 0; i < 40; ++i) { a.sample(64, x); a2.sample(64, y); other.sample(64, z); same = same && x.slots == y.slots && x.levels == y.levels; differs = differs || x.slots != z.slots; }
    CHECK(same && differs);
    // each level has its own stream: changing how much level 2 holds (and what is in it) does not change
    // which level-1 and level-3 transitions are drawn
    LevelBalancedReplay p(2000, 5), q(2000, 5);
    fillLevel(p, 1, 400); fillLevel(p, 2, 600);  fillLevel(p, 3, 300);
    fillLevel(q, 1, 400); fillLevel(q, 2, 1500, 5000); fillLevel(q, 3, 300);
    Batch bp, bq;
    for (int i = 0; i < 25; ++i) {
        p.sample(64, bp); q.sample(64, bq);
        std::vector<std::uint32_t> p1, q1, p3, q3;
        for (std::size_t k = 0; k < bp.n; ++k) { if (bp.levels[k] == 1) p1.push_back(bp.slots[k]); if (bp.levels[k] == 3) p3.push_back(bp.slots[k]); }
        for (std::size_t k = 0; k < bq.n; ++k) { if (bq.levels[k] == 1) q1.push_back(bq.slots[k]); if (bq.levels[k] == 3) q3.push_back(bq.slots[k]); }
        CHECK(p1 == q1 && p3 == q3);
    }
    // uniform inside a level: 300 slots, ~21.3 draws per batch
    LevelBalancedReplay u(1000, 9); fillLevel(u, 1, 300); fillLevel(u, 2, 300); fillLevel(u, 3, 300);
    std::vector<int> hits(300, 0); const int draws = 6000;
    for (int i = 0; i < draws; ++i) { u.sample(64, x); for (std::size_t k = 0; k < x.n; ++k) if (x.levels[k] == 1) ++hits[x.slots[k]]; }
    const double expected = draws * (64.0 / 3.0) / 300.0, sigma = std::sqrt(expected * (1.0 - 64.0 / 3.0 / 300.0));
    int outliers = 0; for (int h : hits) if (std::abs(h - expected) > 6 * sigma) ++outliers;
    CHECK(outliers == 0);
}

// ── Exploration schedules ─────────────────────────────────────────────────────
void testEpsilonSchedules() {
    // legacy: one global epsilon, decayed per episode, reaches 0.08 at episode 504 whatever the levels do
    EpsilonSchedule old(EpsilonMode::Episode, 1.f, 0.08f, {100, 100, 100});
    CHECK(old.epsilon(1, 0) == 1.f && old.epsilon(2, 99999) == 1.f);
    float e503 = 0;
    for (int i = 0; i < 504; ++i) { old.endEpisode(); if (i == 502) e503 = old.epsilon(1, 0); }
    CHECK(e503 > 0.08f && old.epsilon(3, 0) == 0.08f);
    // decisions: per-level, linear, pure function of that level's decision count
    EpsilonSchedule s(EpsilonMode::Decisions, 1.f, 0.05f, {1000, 4000, 2000});
    CHECK(s.epsilon(1, 0) == 1.f && s.epsilon(2, 0) == 1.f && s.epsilon(3, 0) == 1.f);
    CHECK_NEAR(s.epsilon(1, 500), 0.525, 1e-6);                 // halfway through level 1's horizon
    CHECK_NEAR(s.epsilon(2, 500), 1.0 - 0.95 * 500.0 / 4000.0, 1e-6);
    CHECK(s.epsilon(1, 1000) == 0.05f && s.epsilon(1, 123456) == 0.05f);
    CHECK(s.epsilon(2, 1000) > 0.7f && s.epsilon(3, 1000) > 0.5f);   // other levels are NOT affected by level 1's progress
    for (int i = 0; i < 700; ++i) s.endEpisode();                    // episodes do not move it
    CHECK_NEAR(s.epsilon(2, 500), 1.0 - 0.95 * 500.0 / 4000.0, 1e-6);
    float last = 2.f; for (int n = 0; n <= 1200; n += 7) { const float e = s.epsilon(1, n); CHECK(e <= last + 1e-7f && e >= 0.05f); last = e; }   // monotone, bounded
    CHECK(throwsAs<std::invalid_argument>([] { EpsilonSchedule bad(EpsilonMode::Decisions, 1.f, 0.05f, {0, 1, 1}); }));
    CHECK(throwsAs<std::invalid_argument>([] { EpsilonSchedule bad(EpsilonMode::Decisions, 0.01f, 0.05f, {1, 1, 1}); }));
    // defaults used by train_hydronaut follow the measured decision counts
    CHECK(RLConfig::EPS_HORIZON_L1 < RLConfig::EPS_HORIZON_L2 && RLConfig::EPS_HORIZON_L3 < RLConfig::EPS_HORIZON_L2);
}
}  // namespace

int main() {
    return runTests({
        {"Rng: determinism, uniformity, derived seeds",    testRng},
        {"replay: ring buffer overwrite + content",        testReplayRingAndContent},
        {"replay: sampling w/o replacement, uniform",      testReplaySamplingWithoutReplacementAndUniform},
        {"replay: reproducible by seed, O(batch) cost",    testReplayReproducibleAndFast},
        {"semi-MDP: R, gamma^k and Y formulas",            testReturnAndTargetFormulas},
        {"action holder",                                  testActionHolder},
        {"variable-duration + partial-hold transitions",   testVariableDurationAndPartialHold},
        {"policies + episode runner determinism",          testPoliciesAndEpisodeDeterminism},
        {"level-balanced replay: 1/3 per level, rotation", testLevelBalancedBatches},
        {"level-balanced replay: capacity + warm-up",      testLevelBalancedCapacityAndWarmup},
        {"level-balanced replay: independent streams",     testLevelBalancedStreamsAreIndependent},
        {"epsilon schedules (episode vs per-level decisions)", testEpsilonSchedules},
    });
}
