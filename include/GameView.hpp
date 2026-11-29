#pragma once
// ─── GameView.hpp ─────────────────────────────────────────────────────────────
// SFML renderer for a Simulation. It only READS simulation state; it owns the
// purely cosmetic effects (screen shake, bubble wake, toxic smoke, HUD) and never
// feeds anything back into the simulation, so rendering cannot change a run.
//
// The world is always drawn in the fixed 1920x1080 logical space and letterboxed
// into the window, so any window size shows identical gameplay.
#include <SFML/Graphics.hpp>
#include <string>
#include <vector>

#include "Particle.hpp"
#include "Rng.hpp"
#include "Simulation.hpp"

class GameView {
public:
    explicit GameView(sf::RenderWindow& window);

    // Cosmetic reaction to one simulation tick (shake, bubbles, smoke).
    void onTick(const Simulation& sim, const StepResult& result);

    // Draws one complete frame. `overlay` (optional) is shown bottom-right, e.g. the
    // action the AI/human is holding. `showMetrics` draws the F4 panel.
    void render(const Simulation& sim, const std::string& overlay = "");
    void renderPauseOverlay(const Simulation& sim);
    void showGameOver(int score, int grazeScore);   // blocking, ~2 s

    void resize(unsigned width, unsigned height);   // call on sf::Event::Resized
    void toggleDebug()   { m_debug = !m_debug; }
    void toggleMetrics() { m_metrics = !m_metrics; }
    void setMetrics(float fps, float logicMs, float lastReward) { m_fps = fps; m_logicMs = logicMs; m_lastReward = lastReward; }
    void clearEffects();                            // new episode

    static std::string actionLabel(int action);     // "↑ + SPACE" etc.

private:
    void applyViewWithShake();
    void drawBackground();
    void drawSprites(const Simulation& sim);
    void drawSonarRing(const Simulation& sim);
    void drawHUD(const Simulation& sim);
    void drawDebug(const Simulation& sim);
    void drawActionBox(const std::string& text);
    void configureSprite(sf::Sprite& s, const DrawItem& item) const;

    sf::RenderWindow& m_window;
    sf::View          m_view;
    Rng               m_fxRng{777};          // shake jitter only
    ParticleEmitter   m_wake{101}, m_smoke{202};
    std::vector<DrawItem> m_items;           // scratch

    int   m_shakeFrames = 0;
    float m_shakeIntensity = 0.f;
    bool  m_debug = false, m_metrics = false;
    float m_fps = 0.f, m_logicMs = 0.f, m_lastReward = 0.f;
};
