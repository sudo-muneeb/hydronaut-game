// ─── test_simulation ─────────────────────────────────────────────────────────
// The simulation on the REAL sprites (PNG decode only, no display): pixel-accurate
// collisions, every level playable, observations always valid, runs reproducible.
// Run from the repository root (assets/).
#include "Episode.hpp"
#include "MaskLoader.hpp"
#include "ObservationSchema.hpp"
#include "SimTestAccess.hpp"
#include "TestUtil.hpp"

namespace {
const MaskLibrary& masks() { static const MaskLibrary m = loadMaskLibrary("."); return m; }
constexpr int IDLE = encodeAction(4, false, false);

void testPixelAccurateCollision() {
    // A starfish (speed 0, centre-aligned with the player row) approaches the submarine from the
    // right. The first tick where the two bounding boxes overlap must NOT be lethal if only transparent
    // pixels overlap, and the fully overlapping position must be lethal.
    SimConfig c; c.level = LevelId::Level1;
    Simulation base(masks(), c);
    base.reset(1);
    SimulationTestAccess::clearStarfish(base);
    const Vec2 pc = base.player().center();
    const Rect pb = base.player().bounds();

    int overlapsAabbOnly = 0, lethal = 0;
    for (int dx = 300; dx >= -40; dx -= 2) {
        Simulation s = base;
        SimulationTestAccess::clearStarfish(s);
        SimulationTestAccess::addStarfish(s, {pc.x + static_cast<float>(dx), pc.y}, 0.f);
        const Starfish& f = SimulationTestAccess::starfish(s)[0];
        const bool aabb = pb.intersects(f.bounds());
        const bool hit = s.step(IDLE).terminated;
        // (the player drifts nothing: idle from rest, so bounds are unchanged)
        if (aabb && !hit) ++overlapsAabbOnly;
        if (hit) { ++lethal; CHECK(aabb); }   // a lethal hit always needs overlapping boxes
    }
    CHECK_MSG(overlapsAabbOnly > 0, "per-pixel collision must ignore transparent corners of overlapping boxes");
    CHECK(lethal > 0);
    // dead centre is always lethal
    Simulation s = base;
    SimulationTestAccess::clearStarfish(s);
    SimulationTestAccess::addStarfish(s, pc, 0.f);
    CHECK(s.step(IDLE).terminated);
}

void testAllLevelsPlayable() {
    for (int level = 1; level <= 3; ++level) {
        SimConfig c; c.level = static_cast<LevelId>(level); c.maxSteps = 4000; c.idleTimeout = true;
        Simulation sim(masks(), c);
        Rng rng(77);
        int deaths = 0, steps = 0;
        std::vector<float> o(RLConfig::STATE_DIM);
        for (int ep = 0; ep < 15; ++ep) {
            sim.reset(100 + ep);
            for (;;) {
                const StepResult r = sim.step(static_cast<int>(rng.below(kActionCount)));
                sim.observe(o.data());
                for (float v : o) CHECK(std::isfinite(v) && v >= -1.f && v <= 1.f);
                CHECK(std::isfinite(r.reward));
                ++steps;
                if (r.terminated) { ++deaths; CHECK(r.reason == EndReason::Collision || r.reason == EndReason::IdleTimeout); }
                if (r.done()) break;
            }
        }
        CHECK(deaths > 0 && steps > 500);
    }
}

void testEpisodesReproducibleWithRealSprites() {
    for (int level = 1; level <= 3; ++level) {
        EpisodeConfig ec; ec.level = static_cast<LevelId>(level);
        RandomPolicy p1, p2;
        const EpisodeStats a = runEpisode(masks(), ec, p1, episodeSeed(9, level, 3));
        const EpisodeStats b = runEpisode(masks(), ec, p2, episodeSeed(9, level, 3));
        CHECK(a.reward == b.reward && a.frames == b.frames && a.treasures == b.treasures && a.actionCounts == b.actionCounts);
        CHECK(a.frames > 0);
    }
}

void testThreatCountDiagnostics() {
    // Level 1 can keep more than the 8 observed starfish alive. Measure how often (documented in AI_README).
    SimConfig c; c.level = LevelId::Level1; c.maxSteps = 8000;
    Simulation sim(masks(), c);
    Rng rng(3);
    long frames = 0, over8 = 0; int peak = 0;
    for (int ep = 0; ep < 30; ++ep) {
        sim.reset(500 + ep);
        for (;;) {
            // survive as long as possible: kill nothing, but keep the run going by removing hazards that touch the player
            const StepResult r = sim.step(static_cast<int>(rng.below(kActionCount)));
            ++frames;
            const int n = sim.threatCount();
            peak = std::max(peak, n);
            if (n > ObsIndex::ThreatSlots) ++over8;
            if (r.done()) break;
        }
    }
    std::cout << "  level 1 (random play): frames " << frames << ", frames with >8 starfish " << over8 << " (" << 100.0 * over8 / frames << " %), peak " << peak << "\n";
    CHECK(peak >= 1);
}
}  // namespace

int main() {
    return runTests({
        {"pixel-accurate collision (real sprites)", testPixelAccurateCollision},
        {"all three levels playable, observations valid", testAllLevelsPlayable},
        {"episodes reproducible with real sprites",  testEpisodesReproducibleWithRealSprites},
        {"threat-count diagnostics (8-slot limit)",  testThreatCountDiagnostics},
    });
}
