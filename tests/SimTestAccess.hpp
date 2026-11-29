#pragma once
// Test-only access to simulation internals (declared a friend in the headers) so tests
// can stage exact situations instead of waiting for them to happen by chance.
#include "Simulation.hpp"

struct SimulationTestAccess {
    static void setPlayerCenter(Simulation& s, Vec2 c) {
        const Vec2 cur = s.m_player.bounds().center();
        s.m_player.m_xf.position += Vec2{c.x - cur.x, c.y - cur.y};
    }
    static void setPlayerVelocity(Simulation& s, Vec2 v) { s.m_player.m_vel = v; }
    static Obstacle& obstacle(Simulation& s, std::size_t i) { return *s.m_obstacles.at(i); }
    static std::size_t obstacleCount(const Simulation& s) { return s.m_obstacles.size(); }
    static Vec2 obstacleCenter(const Simulation& s, std::size_t i) { return s.m_obstacles.at(i)->bounds().center(); }
    static void addStarfish(Simulation& s, Vec2 center, float speed) {
        const CollisionMask& m = s.m_masks->get(SpriteId::Starfish);
        Starfish f;
        f.xf.texW = m.w; f.xf.texH = m.h;
        const float sc = (WORLD_H * 0.15f) / static_cast<float>(m.h);
        f.xf.scale = {sc, sc};
        f.xf.origin = {m.w * 0.5f, m.h * 0.5f};
        f.x = center.x; f.y = center.y; f.speed = speed;
        f.xf.position = {f.x, f.y};
        s.m_starfish.m_items.push_back(f);
    }
    static void clearStarfish(Simulation& s) { s.m_starfish.m_items.clear(); }
    static std::vector<Starfish>& starfish(Simulation& s) { return s.m_starfish.m_items; }
    static void setTreasureCenter(Simulation& s, Vec2 c) {
        const Vec2 cur = s.m_treasure.bounds().center();
        s.m_treasure.m_xf.position += Vec2{c.x - cur.x, c.y - cur.y};
    }
    static void setIdleFrames(Simulation& s, int n) { s.m_idleFrames = n; }
    // Put a hazard exactly on the player (level 1: a fresh starfish; levels 2/3: obstacle `i`).
    // Used each tick before step(): the hazard then still overlaps the player after both move.
    static void putHazardOnPlayer(Simulation& s, std::size_t i = 0) {
        const Vec2 pc = s.m_player.bounds().center();
        if (s.level() == LevelId::Level1) {
            clearStarfish(s);
            addStarfish(s, pc, 6.f);
        } else {
            Obstacle& o = obstacle(s, i);
            const Vec2 c = o.bounds().center();
            o.m_xf.position += Vec2{pc.x - c.x, pc.y - c.y};
            o.m_x = o.m_xf.position.x;
        }
    }
    // Place the player on the hazard instead (obstacles snap to their path every tick, so
    // for levels 2/3 it is the player that must be moved onto the path point).
    static void putPlayerOnHazard(Simulation& s, std::size_t i = 0) {
        if (s.level() == LevelId::Level1) { putHazardOnPlayer(s); return; }
        setPlayerCenter(s, obstacleCenter(s, i));
    }
};
