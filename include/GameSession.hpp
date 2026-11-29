#pragma once
// ─── GameSession.hpp ──────────────────────────────────────────────────────────
// The human-playable game loop: window events + keyboard → action → Simulation,
// drawn by GameView. It contains no game rules; those live in Simulation, which is
// stepped at a fixed 60 Hz regardless of the display's frame rate.
#include <SFML/Graphics.hpp>
#include <cstdint>
#include "Simulation.hpp"

class GameSession {
public:
    GameSession(sf::RenderWindow& window, LevelId level, std::uint64_t seed);

    // Runs until game over or Escape; returns the final score.
    int run();

private:
    sf::RenderWindow& m_window;
    LevelId           m_level;
    std::uint64_t     m_seed;
};
