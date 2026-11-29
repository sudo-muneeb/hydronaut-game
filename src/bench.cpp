// ─── bench_hydronaut ─────────────────────────────────────────────────────────
// Micro-benchmarks. Prints one "key = value" line per measurement so runs can be
// diffed. Release build recommended. Torch-dependent parts compile only when
// HYDRONAUT_WITH_TORCH is on.
//
//   bench_hydronaut [--steps N] [--episodes N] [--repeats R] [--seed S] [--assets DIR]
//   Every figure is the median/best of R repeats (default 5): single runs are too noisy on a shared machine.
//
//   sim_steps_per_s[Lk]      Simulation::step + observe, random actions, episodes restarted on death
//   episodes_per_s[Lk]       full random-policy episodes (4-8 frame holds, 8000-frame limit)
//   replay_sample64_us       one uniform batch of 64 from a full 50k buffer
//   replay_push_per_s        transitions pushed per second
//   learn_updates_per_s      (Torch) sample(64) + one DQN gradient update
//   threat_slots[...]        how often the 8-slot observation hides a starfish (level 1)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "Episode.hpp"
#include "MaskLoader.hpp"
#include "ReplayBuffer.hpp"

#ifdef HYDRONAUT_WITH_TORCH
#include "DQNAgent.hpp"
#endif

namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Runs `fn` (which returns a rate: work units per second) `repeats` times; prints median and best.
// This machine-independent protocol matters: single runs on a shared desktop vary by 2x.
template <class F>
void report(const char* name, int repeats, F&& fn, const char* extra = "") {
    std::vector<double> r;
    for (int i = 0; i < repeats; ++i) r.push_back(fn());
    std::sort(r.begin(), r.end());
    std::printf("%s = median %.1f  best %.1f  worst %.1f  (n=%d)%s\n", name, r[r.size() / 2], r.back(), r.front(), repeats, extra);
}
}  // namespace

int main(int argc, char** argv) {
    long steps = 200000;
    int episodes = 40, repeats = 5;
    std::uint64_t seed = 7;
    std::string assets = ".";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--steps" && i + 1 < argc) steps = std::stol(argv[++i]);
        else if (a == "--episodes" && i + 1 < argc) episodes = std::stoi(argv[++i]);
        else if (a == "--repeats" && i + 1 < argc) repeats = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--assets" && i + 1 < argc) assets = argv[++i];
        else { std::cerr << "usage: bench_hydronaut [--steps N] [--episodes N] [--repeats R] [--seed S] [--assets DIR]\n"; return 2; }
    }
    try {
        const MaskLibrary masks = loadMaskLibrary(assets);

        for (int l = 1; l <= 3; ++l) {
            const SimConfig sc = gameplayConfig(static_cast<LevelId>(l), RLConfig::MAX_STEPS);
            Simulation sim(masks, sc);
            std::vector<float> obs(RLConfig::STATE_DIM);
            const std::string name = "sim_steps_per_s[L" + std::to_string(l) + "]";
            report(name.c_str(), repeats, [&] {
                Rng rng(seed);
                sim.reset(seed);
                long resets = 0;
                const auto t = Clock::now();
                for (long i = 0; i < steps; ++i) {
                    const StepResult r = sim.step(static_cast<int>(rng.below(kActionCount)));
                    sim.observe(obs.data());
                    if (r.done()) sim.reset(seed + ++resets);
                }
                return steps / since(t);
            }, "   [step + observe, random actions]");
        }

        for (int l = 1; l <= 3; ++l) {
            EpisodeConfig ec; ec.level = static_cast<LevelId>(l);
            const std::string name = "episodes_per_s[L" + std::to_string(l) + "]";
            report(name.c_str(), repeats, [&] {
                RandomPolicy pol;
                const auto t = Clock::now();
                for (int k = 0; k < episodes; ++k) runEpisode(masks, ec, pol, episodeSeed(seed, l, k));
                return episodes / since(t);
            }, "   [random policy, 4-8 frame holds]");
        }

        // ── Does the 8-slot limit hide anything that matters? (level 1 is the only level with > 2 threats)
        // A starfish is "relevant" when it is in the lane the player occupies (|dy| < 230 px) and ahead of
        // it or just passing (-160 < dx < 600 px). Slots hold the 8 NEAREST, so a hidden starfish is by
        // construction farther than all 8 visible ones.
        for (const char* who : {"random", "heuristic"}) {
            long frames = 0, over8 = 0, hiddenRelevant = 0, visibleRelevant = 0; int peak = 0;
            std::unique_ptr<IPolicy> pol;
            if (std::string(who) == "random") pol = std::make_unique<RandomPolicy>(); else pol = std::make_unique<HeuristicPolicy>();
            for (int k = 0; k < 40; ++k) {
                SimConfig sc; sc.level = LevelId::Level1; sc.maxSteps = RLConfig::MAX_STEPS;
                Simulation sim(masks, sc);
                const std::uint64_t es = episodeSeed(seed, 1, k);
                sim.reset(envSeedOf(es)); pol->reset(policySeedOf(es));
                ActionHolder holder(RLConfig::HOLD_MIN, RLConfig::HOLD_MAX, holdSeedOf(es));
                std::vector<float> o(RLConfig::STATE_DIM);
                std::vector<DrawItem> items;
                int action = kActionIdle;
                for (;;) {
                    if (holder.needsDecision()) { sim.observe(o.data()); action = pol->act(o.data()); holder.startHold(); }
                    const StepResult r = sim.step(action);
                    holder.consumeFrame();
                    ++frames;
                    const int n = sim.threatCount();
                    peak = std::max(peak, n);
                    if (n > 8) {
                        ++over8;
                        sim.collectDrawItems(items);
                        const Vec2 pc = sim.player().center();
                        std::vector<std::pair<float, Vec2>> d;
                        for (const DrawItem& it : items)
                            if (it.id == SpriteId::Starfish) { const Vec2 c = it.xf.position; d.push_back({(c.x - pc.x) * (c.x - pc.x) + (c.y - pc.y) * (c.y - pc.y), c}); }
                        std::sort(d.begin(), d.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                        auto relevant = [&](Vec2 c) { return std::abs(c.y - pc.y) < 230.f && c.x - pc.x > -160.f && c.x - pc.x < 600.f; };
                        bool hidden = false;
                        for (std::size_t i = 8; i < d.size(); ++i) hidden = hidden || relevant(d[i].second);
                        hiddenRelevant += hidden;
                    }
                    if (r.done()) break;
                }
            }
            std::printf("threat_slots[L1,%s] frames %ld | frames with >8 starfish %ld (%.2f %%) | peak %d | frames where a HIDDEN starfish is in the danger zone %ld (%.3f %%)\n",
                        who, frames, over8, 100.0 * over8 / frames, peak, hiddenRelevant, 100.0 * hiddenRelevant / frames);
            (void)visibleRelevant;
        }

        ReplayBuffer buf(RLConfig::BUFFER_CAPACITY, seed);
        Rng rng(seed);
        std::vector<float> a(RLConfig::STATE_DIM), b(RLConfig::STATE_DIM);
        for (int i = 0; i < RLConfig::BUFFER_CAPACITY; ++i) {
            for (auto& f : a) f = rng.uniform01();
            for (auto& f : b) f = rng.uniform01();
            buf.push(a.data(), i % 15, rng.uniform01(), 1 + i % 8, i % 97 == 0, b.data());
        }
        report("replay_push_per_s", repeats, [&] {
            const auto t = Clock::now();
            const int n = 200000;
            for (int i = 0; i < n; ++i) buf.push(a.data(), i % 15, 0.5f, 1 + i % 8, false, b.data());
            return n / since(t);
        });

        Batch batch;
        std::size_t sink = 0;
        report("replay_sample64_per_s", repeats, [&] {
            const int n = 20000;
            const auto t = Clock::now();
            for (int i = 0; i < n; ++i) { buf.sample(64, batch); sink += batch.slots[0]; }
            return n / since(t);
        }, "   [batch of 64 from a full 50k buffer; us each = 1e6 / rate]");
        if (sink == 1) std::puts("");

#ifdef HYDRONAUT_WITH_TORCH
        torch::set_num_threads(1);
        DQNAgent agent;
        for (int i = 0; i < 50; ++i) { buf.sample(64, batch); agent.learn(batch); }   // warm-up
        report("learn_updates_per_s", repeats, [&] {
            const int updates = 1000;
            const auto t = Clock::now();
            for (int i = 0; i < updates; ++i) { buf.sample(64, batch); agent.learn(batch); }
            return updates / since(t);
        }, "   [sample(64) + 1 DQN update, 1 thread]");
#endif
    } catch (const std::exception& e) {
        std::cerr << "bench_hydronaut: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
