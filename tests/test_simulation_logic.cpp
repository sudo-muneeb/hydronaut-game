// ─── test_simulation_logic ───────────────────────────────────────────────────
// Regression tests of the simulation rules. Uses solid (rectangular) collision masks, so it
// needs no assets and no SFML. Situations are staged through SimulationTestAccess.
#include "SimTestAccess.hpp"
#include "TestUtil.hpp"
#include "ObservationSchema.hpp"

#include <chrono>
#include <cmath>
#include <thread>

namespace {
const MaskLibrary& masks() { static const MaskLibrary m = MaskLibrary::solid(200, 200); return m; }

Simulation makeSim(int level, int maxSteps = 0, bool idleTimeout = false) {
    return Simulation(masks(), gameplayConfig(static_cast<LevelId>(level), maxSteps, idleTimeout));
}
constexpr int IDLE = encodeAction(4, false, false);
constexpr int DASH = encodeAction(4, true, false);
constexpr int SONAR = encodeAction(4, false, true);
constexpr int RIGHT = encodeAction(3, false, false);

std::vector<int> script(unsigned seed, int n) {
    Rng r(seed);
    std::vector<int> a(n);
    for (int& v : a) v = static_cast<int>(r.below(kActionCount));
    return a;
}

// Stage a hazard on the player, then step. Index of the smooth obstacle per level.
StepResult stepOnHazard(Simulation& s, int action) {
    SimulationTestAccess::putPlayerOnHazard(s, s.level() == LevelId::Level3 ? 1 : 0);
    return s.step(action);
}

// ─────────────────────────────────────────────────────────────────────────────
void testDeterminism() {
    for (int level = 1; level <= 3; ++level) {
        Simulation a = makeSim(level), b = makeSim(level), c = makeSim(level);
        a.reset(99); b.reset(99); c.reset(100);
        const auto acts = script(5, 1500);
        bool same = true;
        std::uint64_t lastA = 0, lastC = 0;
        for (int act : acts) {
            const StepResult ra = a.step(act), rb = b.step(act);
            c.step(act);
            same = same && a.stateHash() == b.stateHash() && ra.reward == rb.reward &&
                   ra.terminated == rb.terminated && a.observation() == b.observation();
            if (ra.done()) { a.reset(a.tick() + 7); b.reset(b.tick() + 7); }
            lastA = a.stateHash(); lastC = c.stateHash();
            if (ra.done()) break;
        }
        CHECK_MSG(same, "same seed + same actions must give identical state, reward and observation");
        CHECK(lastA != lastC);   // a different seed gives a different run
    }
}

void testCopyIsAFullSnapshot() {
    // Replaces the old Memento: the simulation is a value type, so copying it captures the
    // complete state (including the RNG) and restoring is assignment.
    for (int level = 1; level <= 3; ++level) {
        Simulation a = makeSim(level);
        a.reset(7);
        const auto acts = script(11, 2000);
        std::size_t i = 0;
        for (; i < 400; ++i) if (a.step(acts[i]).done()) a.reset(8 + i);
        Simulation snapshot = a;                       // copy construct
        const std::uint64_t h0 = a.stateHash();
        CHECK(snapshot.stateHash() == h0);
        for (std::size_t k = 0; k < 600; ++k) a.step(acts[400 + k]);   // diverge the original
        CHECK(a.stateHash() != h0);
        CHECK(snapshot.stateHash() == h0);             // the snapshot is independent
        a = snapshot;                                  // restore by assignment
        CHECK(a.stateHash() == h0);
        Simulation b = snapshot;
        bool same = true;
        for (std::size_t k = 0; k < 600; ++k) {
            const StepResult ra = a.step(acts[400 + k]), rb = b.step(acts[400 + k]);
            same = same && a.stateHash() == b.stateHash() && ra.reward == rb.reward && ra.terminated == rb.terminated;
            if (ra.done()) break;
        }
        CHECK_MSG(same, "a restored copy must replay identically");
    }
}

void testResetClearsEverything() {
    for (int level = 1; level <= 3; ++level) {
        Simulation s = makeSim(level, 0, true);
        s.reset(3);
        const auto acts = script(21, 800);
        for (int act : acts) { SimulationTestAccess::putPlayerOnHazard(s); if (s.step(act).done()) break; }
        // Make sure the abilities really were used so the test means something.
        Simulation s2 = makeSim(level, 0, true);
        s2.reset(3);
        s2.step(DASH); s2.step(SONAR);
        CHECK(s2.sonarActive() && !s2.player().dashAvailable());
        s2.reset(3);
        Simulation fresh = makeSim(level, 0, true);
        fresh.reset(3);
        CHECK(s2.stateHash() == fresh.stateHash());
        CHECK(s2.tick() == 0 && s2.score() == 0 && s2.grazeScore() == 0 && s2.treasuresCollected() == 0 && s2.idleFrames() == 0);
        CHECK(s2.sonarReady() && !s2.sonarActive() && s2.sonarCooldownTicks() == 0);
        CHECK(s2.player().dashAvailable() && !s2.player().isDashing() && s2.player().velocity() == Vec2(0.f, 0.f));
        // and a used-then-reset simulation replays exactly like a fresh one
        s.reset(3);
        CHECK(s.stateHash() == fresh.stateHash());
    }
}

void testDashImmunityAllLevels() {
    for (int level = 1; level <= 3; ++level) {
        // Control: without a dash the staged hazard kills at once.
        {
            Simulation s = makeSim(level); s.reset(4);
            const StepResult r = stepOnHazard(s, IDLE);
            CHECK_MSG(r.terminated && r.reason == EndReason::Collision, "hazard on the player must be lethal without a dash");
        }
        Simulation s = makeSim(level); s.reset(4);
        int survived = 0;
        for (int i = 0; i < DASH_IFRAME_FRAMES; ++i) {
            const StepResult r = stepOnHazard(s, i == 0 ? DASH : IDLE);
            if (i == 0) CHECK((r.events & EvDashStarted) != 0);
            if (r.terminated) break;
            ++survived;
        }
        CHECK_MSG(survived == DASH_IFRAME_FRAMES, "dash must give exactly DASH_IFRAME_FRAMES immune ticks");
        const StepResult after = stepOnHazard(s, IDLE);
        CHECK_MSG(after.terminated && (after.events & EvCollision), "the tick after the window must be lethal again");
    }
}

void testDashCooldownIsTickBased() {
    Simulation s = makeSim(1); s.reset(5);
    CHECK((s.step(DASH).events & EvDashStarted) != 0);
    for (int n = 1; n < DASH_COOLDOWN_TICKS; ++n) {
        SimulationTestAccess::clearStarfish(s);
        const StepResult r = s.step(DASH);
        CHECK_MSG((r.events & EvDashStarted) == 0, "dash must stay on cooldown for 180 ticks");
        if (r.events & EvDashStarted) break;
    }
    SimulationTestAccess::clearStarfish(s);
    CHECK((s.step(DASH).events & EvDashStarted) != 0);   // exactly 180 ticks after the first dash
}

void testSonarSlowsAllObstacles() {
    for (int level = 1; level <= 3; ++level) {
        Simulation withSonar = makeSim(level), control = makeSim(level);
        withSonar.reset(12); control.reset(12);
        if (level == 1) {                                   // existing starfish must slow down too
            for (Simulation* s : {&withSonar, &control}) {
                SimulationTestAccess::clearStarfish(*s);
                SimulationTestAccess::addStarfish(*s, {1500.f, 200.f}, 10.f);
                SimulationTestAccess::addStarfish(*s, {1700.f, 900.f}, 14.f);
            }
        }
        // Place the player somewhere safe so neither run dies.
        SimulationTestAccess::setPlayerCenter(withSonar, {60.f, 60.f});
        SimulationTestAccess::setPlayerCenter(control, {60.f, 60.f});
        const StepResult rs = withSonar.step(SONAR);
        control.step(IDLE);
        CHECK((rs.events & EvSonarFired) != 0);
        const std::size_t n = level == 1 ? withSonar.threatCount() : SimulationTestAccess::obstacleCount(withSonar);
        int compared = 0;
        for (std::size_t i = 0; i < n; ++i) {
            Vec2 vs, vc;
            if (level == 1) { vs = SimulationTestAccess::starfish(withSonar)[i].vel; vc = SimulationTestAccess::starfish(control)[i].vel; }
            else { vs = SimulationTestAccess::obstacle(withSonar, i).velocity(); vc = SimulationTestAccess::obstacle(control, i).velocity(); }
            if (std::abs(vc.x) < 1.f) continue;
            ++compared;
            CHECK_NEAR(vs.x / vc.x, SONAR_SLOW_FACTOR, 1e-3);
        }
        CHECK(compared >= 1);
    }
}

void testSonarTimersAndBonus() {
    // Level 2 sine obstacle has constant x-speed 4.5 px/tick and does not wrap within the window.
    Simulation s = makeSim(2); s.reset(31);
    Simulation control = makeSim(2); control.reset(31);
    SimulationTestAccess::setPlayerCenter(s, {60.f, 60.f});
    SimulationTestAccess::setPlayerCenter(control, {60.f, 60.f});
    const StepResult fire = s.step(SONAR);
    const StepResult plain = control.step(IDLE);
    CHECK_NEAR(fire.reward - plain.reward, SONAR_FIRE_BONUS, 1e-5);
    CHECK(s.sonarActive() && !s.sonarReady());

    int slowedSteps = 1;                                    // the firing step itself is slowed
    const float baseSpeed = 4.5f;
    for (int n = 1; n < 400; ++n) {
        SimulationTestAccess::setPlayerCenter(s, {60.f, 60.f});
        const StepResult r = s.step(IDLE);
        if (r.terminated) break;
        const float vx = std::abs(SimulationTestAccess::obstacle(s, 0).velocity().x);
        if (n < SONAR_ACTIVE_TICKS) { CHECK_NEAR(vx, baseSpeed * SONAR_SLOW_FACTOR, 1e-3); ++slowedSteps; }
        if (n == SONAR_ACTIVE_TICKS) { CHECK_NEAR(vx, baseSpeed, 1e-3); }
        if (n == SONAR_ACTIVE_TICKS - 1) {
            CHECK(!s.sonarActive());
            CHECK(s.sonarCooldownTicks() == SONAR_COOLDOWN_TICKS);
            CHECK((r.events & EvSonarEnded) != 0);
        }
        // cooldown: ready exactly SONAR_COOLDOWN_TICKS ticks after the pulse ended
        const int readyAt = SONAR_ACTIVE_TICKS - 1 + SONAR_COOLDOWN_TICKS;
        if (n < readyAt) CHECK(!s.sonarReady());
        if (n == readyAt) { CHECK(s.sonarReady()); break; }
        if (n > SONAR_ACTIVE_TICKS && (n % 50) == 0) CHECK(s.sonarCooldownTicks() == readyAt - n);
    }
    CHECK(slowedSteps == SONAR_ACTIVE_TICKS);
    CHECK(s.sonarReady());

    // Firing on cooldown does nothing and earns nothing.
    Simulation t = makeSim(2); t.reset(31);
    Simulation u = makeSim(2); u.reset(31);
    SimulationTestAccess::setPlayerCenter(t, {60.f, 60.f}); SimulationTestAccess::setPlayerCenter(u, {60.f, 60.f});
    t.step(SONAR); u.step(SONAR);
    for (int i = 0; i < SONAR_ACTIVE_TICKS + 5; ++i) { SimulationTestAccess::setPlayerCenter(t, {60.f, 60.f}); SimulationTestAccess::setPlayerCenter(u, {60.f, 60.f}); t.step(IDLE); u.step(IDLE); }
    CHECK(!t.sonarReady());
    const StepResult early = t.step(SONAR);
    const StepResult noop  = u.step(IDLE);
    CHECK((early.events & EvSonarFired) == 0);
    CHECK_NEAR(early.reward, noop.reward, 1e-6);
}

void testMovementAndBoundaries() {
    {   // exact acceleration + drag for one tick from rest
        Simulation s = makeSim(1); s.reset(1);
        SimulationTestAccess::clearStarfish(s);
        s.step(RIGHT);
        CHECK_NEAR(s.player().velocity().x, PLAYER_ACCEL * PLAYER_DRAG, 1e-6);
        CHECK_NEAR(s.player().velocity().y, 0.0, 1e-9);
    }
    const int dirs[4] = {0, 1, 2, 3};
    for (int dir : dirs) {
        for (bool dashing : {false, true}) {
            Simulation s = makeSim(1); s.reset(2);
            SimulationTestAccess::setPlayerCenter(s, {WORLD_W * 0.5f, WORLD_H * 0.5f});   // room to reach top speed
            float maxSpeed = 0.f;
            for (int i = 0; i < 400; ++i) {
                SimulationTestAccess::clearStarfish(s);
                s.step(encodeAction(dir, dashing && i % 61 == 0, false));
                const Rect b = s.player().bounds();
                CHECK(b.left >= -1e-3f && b.top >= -1e-3f && b.left + b.width <= WORLD_W + 1e-3f && b.top + b.height <= WORLD_H + 1e-3f);
                if (!s.player().isDashing()) maxSpeed = std::max(maxSpeed, s.player().velocity().length());
            }
            CHECK(maxSpeed <= PLAYER_MAX_SPEED + 1e-4f);
            if (!dashing && dir >= 2) CHECK(maxSpeed >= PLAYER_MAX_SPEED - 1e-3f);   // the cap is actually reached (up/down hit the wall first)
        }
    }
    {   // hitting the wall zeroes that axis' velocity
        Simulation s = makeSim(1); s.reset(2);
        for (int i = 0; i < 300; ++i) { SimulationTestAccess::clearStarfish(s); s.step(encodeAction(2, false, false)); }   // left
        const Rect b = s.player().bounds();
        CHECK_NEAR(b.left, 0.0, 1e-3);
        CHECK_NEAR(s.player().velocity().x, 0.0, 1e-6);
    }
}

void testEpisodeEndKinds() {
    {   // time limit = truncation, never termination
        Simulation s = makeSim(1, 50); s.reset(9);
        StepResult r;
        for (int i = 0; i < 50; ++i) {
            SimulationTestAccess::clearStarfish(s);
            r = s.step(IDLE);
            if (i < 49) CHECK(!r.done());
        }
        CHECK(r.truncated && !r.terminated && r.reason == EndReason::TimeLimit);
    }
    for (int level = 1; level <= 3; ++level) {   // collision = termination with the level's penalty
        Simulation s = makeSim(level, 1000); s.reset(9);
        const StepResult r = stepOnHazard(s, IDLE);
        CHECK(r.terminated && !r.truncated && r.reason == EndReason::Collision);
        CHECK_NEAR(r.reward, level == 1 ? -50.0 : -100.0, 1e-4);
    }
    {   // idle timeout: levels 2/3 only, and only when enabled
        Simulation on = makeSim(2, 0, true), off = makeSim(2, 0, false), l1 = makeSim(1, 0, true);
        for (Simulation* s : {&on, &off, &l1}) { s->reset(6); SimulationTestAccess::setIdleFrames(*s, IDLE_TIMEOUT_FRAMES); }
        SimulationTestAccess::clearStarfish(l1);
        const StepResult a = on.step(IDLE), b = off.step(IDLE), c = l1.step(IDLE);
        CHECK(a.terminated && a.reason == EndReason::IdleTimeout);
        CHECK_NEAR(a.reward, -50.0, 1e-4);
        CHECK(!b.done());
        CHECK(!c.done());
    }
}

void testTreasureRules() {
    for (int level = 2; level <= 3; ++level) {
        Simulation s = makeSim(level); s.reset(17);
        // Treasure on the player, no hazard: collected, +100, respawned inside the safe margin.
        SimulationTestAccess::setTreasureCenter(s, s.player().center());
        const Vec2 before = s.treasure().bounds().center();
        const StepResult r = s.step(IDLE);
        CHECK(!r.done() && (r.events & EvTreasure) && s.treasuresCollected() == 1);
        CHECK_NEAR(r.reward, 100.0, 1e-3);
        CHECK(s.score() >= 10);
        const Rect t = s.treasure().bounds();
        CHECK(t.left >= WORLD_W * 0.15f - 1.f && t.top >= WORLD_H * 0.15f - 1.f);
        CHECK(t.center().x != before.x || t.center().y != before.y);
        // No stale shaping after a collection (the previous distance was invalidated).
        CHECK_NEAR(s.step(IDLE).reward, 0.0, 1e-5);

        // A lethal hit on the same tick beats the pick-up.
        Simulation d = makeSim(level); d.reset(17);
        SimulationTestAccess::putPlayerOnHazard(d, level == 3 ? 1 : 0);
        SimulationTestAccess::setTreasureCenter(d, d.player().center());
        const StepResult rd = d.step(IDLE);
        CHECK(rd.terminated && d.treasuresCollected() == 0 && (rd.events & EvTreasure) == 0);
    }
}

void testNoStaleShapingAfterReset() {
    // The original level 2 never reset its "previous distance": the first step of a new
    // episode could pay a huge bogus shaping reward. Level 3 did reset it.
    for (int level = 2; level <= 3; ++level) {
        Simulation s = makeSim(level); s.reset(1);
        for (int i = 0; i < 30; ++i) { SimulationTestAccess::setPlayerCenter(s, {60.f, 60.f}); s.step(RIGHT); }
        s.reset(2);
        CHECK_NEAR(s.step(IDLE).reward, 0.0, 1e-6);
    }
}

void testGrazeAndEvents() {
    Simulation s = makeSim(2); s.reset(3);
    const Vec2 oc = SimulationTestAccess::obstacleCenter(s, 0);
    // 146 px apart horizontally: outside the 135 px core overlap (81 + 54), inside the 157 px graze zone.
    // The player goes on the side with room inside the world.
    const float side = oc.x > WORLD_W * 0.5f ? -146.f : 146.f;
    SimulationTestAccess::setPlayerCenter(s, {oc.x + side, std::min(std::max(oc.y, 80.f), WORLD_H - 80.f)});
    const StepResult r = s.step(IDLE);
    CHECK(!r.terminated);
    CHECK((r.events & EvGraze) != 0 && r.grazeCount >= 1 && s.grazeScore() >= 1);
}

void testObservationSchema() {
    // 1. ranges/finite over long random play on every level
    for (int level = 1; level <= 3; ++level) {
        Simulation s = makeSim(level, 3000, true); s.reset(41);
        const auto acts = script(8, 6000);
        std::vector<float> o(RLConfig::STATE_DIM);
        for (int act : acts) {
            s.observe(o.data());
            for (int i = 0; i < RLConfig::STATE_DIM; ++i) {
                CHECK(std::isfinite(o[i]));
                const bool signedFeature = i == ObsIndex::PlayerVx || i == ObsIndex::PlayerVy || i == ObsIndex::TreasureDx ||
                                           i == ObsIndex::TreasureDy ||
                                           (i >= ObsIndex::ThreatBase && ((i - ObsIndex::ThreatBase) % ObsIndex::ThreatStride) >= 1);
                CHECK(o[i] <= 1.f && o[i] >= (signedFeature ? -1.f : 0.f));
            }
            if (s.step(act).done()) s.reset(s.tick() + 100);
        }
    }
    // 2. identical meaning in every level: at reset the player block is identical
    std::vector<std::vector<float>> at;
    for (int level = 1; level <= 3; ++level) { Simulation s = makeSim(level); s.reset(5); at.push_back(s.observation()); }
    for (int i = ObsIndex::PlayerX; i <= ObsIndex::Idle; ++i) { CHECK(at[0][i] == at[1][i]); CHECK(at[1][i] == at[2][i]); }
    for (int l = 0; l < 3; ++l) for (int k = 0; k < 3; ++k) CHECK(at[l][ObsIndex::Level + k] == (k == l ? 1.f : 0.f));
    CHECK(at[0][ObsIndex::TreasurePresent] == 0.f && at[0][ObsIndex::TreasureDx] == 0.f && at[0][ObsIndex::TreasureDy] == 0.f);
    CHECK(at[1][ObsIndex::TreasurePresent] == 1.f && at[2][ObsIndex::TreasurePresent] == 1.f);
    // 3. levels 2/3: two threats, six empty zero slots, same slot layout as level 1
    for (int l = 1; l <= 2; ++l)
        for (int slot = 2; slot < ObsIndex::ThreatSlots; ++slot)
            for (int k = 0; k < ObsIndex::ThreatStride; ++k)
                CHECK(at[l][ObsIndex::ThreatBase + slot * ObsIndex::ThreatStride + k] == 0.f);
    // 4. ability features track the real state
    {
        Simulation s = makeSim(1); s.reset(5);
        SimulationTestAccess::clearStarfish(s);
        s.step(DASH);
        auto o = s.observation();
        CHECK_NEAR(o[ObsIndex::DashInvuln], 0.9, 1e-6);
        CHECK_NEAR(o[ObsIndex::DashCooldown], 179.0 / 180.0, 1e-6);
        SimulationTestAccess::clearStarfish(s);
        s.step(SONAR);
        o = s.observation();
        CHECK_NEAR(o[ObsIndex::SonarActive], 1.0 - 1.0 / SONAR_ACTIVE_TICKS, 1e-6);
        CHECK(o[ObsIndex::SonarCooldown] == 1.f);
        Simulation v = makeSim(1); v.reset(5);
        SimulationTestAccess::clearStarfish(v);
        v.step(RIGHT);
        CHECK_NEAR(v.observation()[ObsIndex::PlayerVx], PLAYER_ACCEL * PLAYER_DRAG / PLAYER_MAX_SPEED, 1e-6);
    }
    // 5. threat slots: nearest first, relative coordinates, velocities; 8-slot truncation is explicit
    {
        Simulation s = makeSim(1); s.reset(5);
        SimulationTestAccess::clearStarfish(s);
        const Vec2 pc = s.player().center();
        for (int i = 0; i < 12; ++i)   // 12 starfish, inserted farthest first
            SimulationTestAccess::addStarfish(s, {pc.x + 1500.f - 100.f * i, pc.y + 50.f}, 6.f);
        CHECK(s.threatCount() == 12);
        const auto o = s.observation();
        float prev = -1.f;
        for (int slot = 0; slot < ObsIndex::ThreatSlots; ++slot) {
            const float* t = &o[ObsIndex::ThreatBase + slot * ObsIndex::ThreatStride];
            CHECK(t[ObsIndex::ThreatPresent] == 1.f);
            CHECK(t[ObsIndex::ThreatDx] * WORLD_W >= prev);
            prev = t[ObsIndex::ThreatDx] * WORLD_W;
            CHECK_NEAR(t[ObsIndex::ThreatDy] * WORLD_H, 50.0, 1.0);
        }
        // the 8 kept are the 8 nearest: dx = 400 .. 1100 (starfish centres move with bounds; allow a pixel of slack)
        CHECK_NEAR(o[ObsIndex::ThreatBase + ObsIndex::ThreatDx] * WORLD_W, 400.0, 1.0);
        CHECK_NEAR(o[ObsIndex::ThreatBase + 7 * ObsIndex::ThreatStride + ObsIndex::ThreatDx] * WORLD_W, 1100.0, 1.0);
    }
}

void testLevel1SpeedRamp() {
    Simulation s = makeSim(1); s.reset(77);
    int checked = 0;
    std::size_t known = 0;
    for (int i = 0; i < 1500; ++i) {
        // keep the player alive: remove starfish that would hit it
        auto& items = SimulationTestAccess::starfish(s);
        items.erase(std::remove_if(items.begin(), items.end(), [&](const Starfish& f) {
            return std::abs(f.y - s.player().center().y) < 300.f; }), items.end());
        known = items.size();
        const int tickBefore = s.tick();
        s.step(IDLE);
        const auto& after = SimulationTestAccess::starfish(s);
        if (after.size() == known + 1 || (after.size() == known && false)) {
            const float expect = 6.f * std::pow(SCORE_SPEED_EXPONENT, std::min(tickBefore, SCORE_SPEED_THRESHOLD - 1) / 100.f);
            CHECK_NEAR(after.back().speed, expect, 1e-4 * expect);
            ++checked;
        }
    }
    CHECK(checked >= 20);   // a spawn every ~50 ticks
}

void testNoWallClockDependence() {
    for (int level = 1; level <= 3; ++level) {
        Simulation fast = makeSim(level), slow = makeSim(level);
        fast.reset(61); slow.reset(61);
        const auto acts = script(3, 250);
        for (int act : acts) {
            fast.step(act);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));   // real time passes; the game must not care
            slow.step(act);
            if (fast.stateHash() != slow.stateHash()) { CHECK(false); break; }
        }
    }
}

void testActionValidation() {
    Simulation s = makeSim(2); s.reset(1);
    CHECK(throwsAs<std::invalid_argument>([&] { s.step(-1); }));
    CHECK(throwsAs<std::invalid_argument>([&] { s.step(kActionCount); }));
    for (int a = 0; a < kActionCount; ++a) { Simulation t = makeSim(2); t.reset(1); CHECK(!t.step(a).truncated); }
    // codec round trip
    for (int a = 0; a < kActionCount; ++a) { const auto d = decodeAction(a); CHECK(encodeAction(d.direction, d.dash, d.sonar) == a); }
}

void testSameMechanicsForHumanAndAi() {
    // Human play is the same simulation with maxSteps = 0 and idleTimeout off; feeding it the
    // exact action stream of a training-configured run must give the same physics.
    for (int level = 1; level <= 3; ++level) {
        Simulation human = makeSim(level, 0, false), rl = makeSim(level, 8000, true);
        human.reset(13); rl.reset(13);
        const auto acts = script(17, 600);
        for (int a : acts) {
            const StepResult h = human.step(a), r = rl.step(a);
            if (r.terminated && r.reason == EndReason::IdleTimeout) break;   // the only rule that differs
            if (human.stateHash() != rl.stateHash() || h.reward != r.reward || h.terminated != r.terminated) { CHECK(false); break; }
            if (h.done()) break;
        }
    }
}

// ── Schema 3: level-1 difficulty progress (observation index 55) ──────────────────────────────
void testDifficultyFeature() {
    static_assert(ObsIndex::Difficulty == 55 && ObsIndex::Total == 56 && RLConfig::STATE_DIM == 56, "schema 3 layout");
    // schema 3 only APPENDS: indices 0..54 keep their schema-2 meaning (the schema-2 baseline reads them unchanged)
    static_assert(ObsIndex::Schema2Total == 55 && RLConfig::STATE_DIM_SCHEMA2 == 55, "schema-2 prefix");
    // levels 2 and 3 never use it
    for (int level = 2; level <= 3; ++level) {
        Simulation s = makeSim(level); s.reset(3);
        for (int t = 0; t < 700; ++t) { CHECK(s.observation()[ObsIndex::Difficulty] == 0.f); if (s.step(IDLE).done()) break; }
        CHECK(s.difficultyProgress() == 0.f);
    }
    // level 1: p = min(tick, 499) / 499, exactly 0 at reset, 1 once the speed ramp has stopped
    Simulation s = makeSim(1); s.reset(5);
    SimulationTestAccess::clearStarfish(s);
    CHECK(s.observation()[ObsIndex::Difficulty] == 0.f);
    int spawnsChecked = 0;
    for (int t = 0; t < 900; ++t) {
        SimulationTestAccess::setPlayerCenter(s, {WORLD_W * 0.5f, WORLD_H * 0.5f});
        const int tick = s.tick();
        const float p = s.observation()[ObsIndex::Difficulty];
        CHECK_NEAR(p, std::min(tick, SCORE_SPEED_THRESHOLD - 1) / double(SCORE_SPEED_THRESHOLD - 1), 1e-6);
        CHECK(p >= 0.f && p <= 1.f);
        const std::size_t before = SimulationTestAccess::starfish(s).size();
        const StepResult r = s.step(IDLE);
        if (r.done()) { s.reset(5 + t); SimulationTestAccess::clearStarfish(s); continue; }
        auto& fish = SimulationTestAccess::starfish(s);
        if (fish.size() > before) {
            // a starfish spawned during this tick: its speed is the ramp at the tick BEFORE the step,
            // which is exactly what observation index 55 told the agent
            const float expected = INITIAL_OBSTACLE_SPEED * std::pow(SCORE_SPEED_EXPONENT, p * (SCORE_SPEED_THRESHOLD - 1) / 100.f);
            CHECK_NEAR(fish.back().speed, expected, 1e-4 * expected);
            ++spawnsChecked;
        }
        if (s.tick() % 100 == 0) SimulationTestAccess::clearStarfish(s);   // keep the staged player alive
    }
    CHECK(spawnsChecked >= 5);
    // saturation: after 499 ticks the feature is 1 and stays there
    Simulation q = makeSim(1); q.reset(8);
    for (int t = 0; t < 520; ++t) { SimulationTestAccess::clearStarfish(q); q.step(IDLE); }
    CHECK(q.observation()[ObsIndex::Difficulty] == 1.f);
    // the feature is a function of the tick alone: the same on every seed
    Simulation a = makeSim(1), b = makeSim(1); a.reset(1); b.reset(2);
    for (int t = 0; t < 120; ++t) { SimulationTestAccess::clearStarfish(a); SimulationTestAccess::clearStarfish(b); a.step(IDLE); b.step(IDLE); }
    CHECK(a.observation()[ObsIndex::Difficulty] == b.observation()[ObsIndex::Difficulty]);
}

// ── Level-1 danger level: the bounded potential used for reward shaping ───────────────────────
void testDangerPotential() {
    // only level 1 has one
    for (int level = 2; level <= 3; ++level) { Simulation s = makeSim(level); s.reset(1); CHECK(s.dangerLevel() == 0.f); }
    Simulation s = makeSim(1); s.reset(1);
    SimulationTestAccess::clearStarfish(s);
    CHECK(s.dangerLevel() == 0.f);                                   // nothing on the screen
    const Vec2 pc = s.player().center();
    auto danger = [&](Vec2 rel, float speed) {                       // single starfish at pc + rel moving left at `speed`
        SimulationTestAccess::clearStarfish(s);
        SimulationTestAccess::addStarfish(s, {pc.x + rel.x, pc.y + rel.y}, speed);
        SimulationTestAccess::starfish(s).back().vel = {-speed, 0.f};
        return s.dangerLevel();
    };
    const float headOn = danger({300.f, 0.f}, 10.f);                 // on a collision course, reaches the submarine within the horizon
    const float otherLane = danger({300.f, 600.f}, 10.f);            // same x, far away vertically: never close
    const float tooFar = danger({1500.f, 0.f}, 6.f);                 // on course but beyond the look-ahead
    const float offset = danger({300.f, 135.f}, 10.f);               // misses by one contact length
    CHECK(headOn > 0.95f && headOn <= 1.f);
    CHECK(otherLane < 0.01f);
    CHECK(tooFar < 0.05f);
    CHECK(offset < headOn && offset > otherLane);                    // graded, not binary
    CHECK(danger({300.f, 135.f}, 10.f) > danger({300.f, 200.f}, 10.f) && danger({300.f, 200.f}, 10.f) > danger({300.f, 300.f}, 10.f));
    // a starfish that has passed is not a threat any more: gone smoothly, never a jump
    float prev = danger({-100.f, 0.f}, 10.f), maxJump = 0.f;
    for (float x = -100.f; x >= -400.f; x -= 5.f) { const float d = danger({x, 0.f}, 10.f); maxJump = std::max(maxJump, std::abs(d - prev)); prev = d; }
    CHECK(prev == 0.f && maxJump < 0.2f);
    // the player's own motion counts (relative velocity): moving toward a starfish's lane raises the danger
    SimulationTestAccess::clearStarfish(s);
    SimulationTestAccess::addStarfish(s, {pc.x + 500.f, pc.y - 400.f}, 6.f);            // above and ahead
    SimulationTestAccess::starfish(s).back().vel = {-6.f, 0.f};
    SimulationTestAccess::setPlayerVelocity(s, {0.f, 0.f});
    const float still = s.dangerLevel();
    SimulationTestAccess::setPlayerVelocity(s, {0.f, 9.f});                              // down, away from it
    const float away = s.dangerLevel();
    SimulationTestAccess::setPlayerVelocity(s, {0.f, -9.f});                             // up, toward it
    const float toward = s.dangerLevel();
    CHECK(away <= still + 1e-6f && still <= toward + 1e-6f && toward > away);
    // bounded and well behaved over long random play: always in [0,1], no NaN, small per-tick changes
    for (int k = 0; k < 3; ++k) {
        Simulation r = makeSim(1); r.reset(100 + k);
        const auto acts = script(31 + k, 4000);
        float last = 0.f; int steps = 0, bigJumps = 0;
        for (int a : acts) {
            const StepResult st = r.step(a);
            const float d = r.dangerLevel();
            CHECK(std::isfinite(d) && d >= 0.f && d <= 1.f);
            if (steps > 0 && !st.done() && std::abs(d - last) > 0.3f) ++bigJumps;
            last = d; ++steps;
            if (st.done()) { r.reset(r.tick() + 5); last = 0.f; steps = 0; }
        }
        // The potential follows the true state, so a dash start (velocity x4) or a wall hit (velocity zeroed) moves the
        // predicted drift of the submarine at once and can change D by a lot. Everything else is gradual:
        // in 4,000 ticks of random play only a handful of ticks may change D by more than 0.3.
        CHECK_MSG(bigJumps <= 8, "danger must change gradually from tick to tick (jumps > 0.3: " + std::to_string(bigJumps) + ")");
    }
}
}  // namespace

int main() {
    return runTests({
        {"determinism (same seed => same run)",        testDeterminism},
        {"copy is a full, independent snapshot",       testCopyIsAFullSnapshot},
        {"reset clears all state and timers",          testResetClearsEverything},
        {"dash immunity, all 3 levels, exact window",  testDashImmunityAllLevels},
        {"dash cooldown counts ticks",                 testDashCooldownIsTickBased},
        {"sonar slows every obstacle, all levels",     testSonarSlowsAllObstacles},
        {"sonar duration/cooldown/bonus (ticks)",      testSonarTimersAndBonus},
        {"movement, drag, speed cap, boundaries",      testMovementAndBoundaries},
        {"terminated vs truncated vs idle timeout",    testEpisodeEndKinds},
        {"treasure rules and collision precedence",    testTreasureRules},
        {"no stale treasure shaping after reset",      testNoStaleShapingAfterReset},
        {"graze + events",                             testGrazeAndEvents},
        {"observation schema v3",                      testObservationSchema},
        {"level-1 speed ramp",                         testLevel1SpeedRamp},
        {"schema 3: level-1 difficulty feature",      testDifficultyFeature},
        {"level-1 danger potential is bounded + smooth", testDangerPotential},
        {"no wall-clock dependence",                   testNoWallClockDependence},
        {"action validation + codec",                  testActionValidation},
        {"human rules == RL rules (same physics)",     testSameMechanicsForHumanAndAi},
    });
}
