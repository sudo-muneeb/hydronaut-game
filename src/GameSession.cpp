#include "GameSession.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#include "AssetManager.hpp"
#include "CommandQueue.hpp"
#include "Constants.hpp"
#include "GameView.hpp"
#include "InputHandler.hpp"

namespace {
// Optional command telemetry: off unless HYDRONAUT_TELEMETRY names a file.
std::string telemetryPath() {
    const char* p = std::getenv("HYDRONAUT_TELEMETRY");
    return p ? p : "";
}

}  // namespace

GameSession::GameSession(sf::RenderWindow& window, LevelId level, std::uint64_t seed)
    : m_window(window), m_level(level), m_seed(seed) {}

int GameSession::run() {
    const SimConfig cfg = gameplayConfig(m_level);   // official rules: no time limit, no idle timeout
    Simulation sim(AssetManager::instance().masks(), cfg);
    sim.reset(m_seed);

    GameView view(m_window);
    CommandQueue commands(telemetryPath());
    ActionCollector collector;

    bool paused = false, pKeyDown = false, f4Down = false, gameOver = false, died = false;
    float lastReward = 0.f;
    sf::Clock frameClock, fpsClock;
    int frames = 0;
    float fps = 0.f, logicMs = 0.f;
    double accumulator = 0.0;

    while (m_window.isOpen() && !gameOver) {
        sf::Event ev;
        while (m_window.pollEvent(ev)) {
            if (ev.type == sf::Event::Closed) { m_window.close(); return sim.score(); }
            if (ev.type == sf::Event::Resized) view.resize(ev.size.width, ev.size.height);
            if (ev.type == sf::Event::KeyPressed) {
                if (ev.key.code == sf::Keyboard::P && !pKeyDown) { paused = !paused; pKeyDown = true; }
                if (ev.key.code == sf::Keyboard::Escape) gameOver = true;
                if (ev.key.code == sf::Keyboard::F3) view.toggleDebug();
                if (ev.key.code == sf::Keyboard::F4 && !f4Down) { view.toggleMetrics(); f4Down = true; }
            }
            if (ev.type == sf::Event::KeyReleased) {
                if (ev.key.code == sf::Keyboard::P) pKeyDown = false;
                if (ev.key.code == sf::Keyboard::F4) f4Down = false;
            }
        }
        if (!m_window.isOpen() || gameOver) break;

        if (paused) {
            view.renderPauseOverlay(sim);
            frameClock.restart();
            accumulator = 0.0;
            sf::sleep(sf::milliseconds(16));
            continue;
        }

        // Fixed-timestep simulation: the game speed does not depend on the frame rate.
        accumulator += std::min(frameClock.restart().asSeconds(), 0.25f);
        const auto t0 = std::chrono::steady_clock::now();
        while (accumulator >= TICK_DT && !died) {
            InputHandler::pollAndQueue(commands);
            commands.process(collector);
            const int action = collector.takeAction();

            const StepResult r = sim.step(action);

            view.onTick(sim, r);
            lastReward = r.reward;
            died = r.terminated;
            accumulator -= TICK_DT;
        }
        logicMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();

        ++frames;
        if (fpsClock.getElapsedTime().asSeconds() >= 0.5f) {
            fps = static_cast<float>(frames) / fpsClock.restart().asSeconds();
            frames = 0;
        }
        view.setMetrics(fps, logicMs, lastReward);
        view.render(sim, GameView::actionLabel(InputHandler::pollCompositeAction()));

        if (died) {
            sf::sleep(sf::milliseconds(HIT_STOP_MS));
            gameOver = true;
        }
    }

    view.showGameOver(sim.score(), sim.grazeScore());
    return sim.score();
}
