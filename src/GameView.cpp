#include "GameView.hpp"
#include "AssetManager.hpp"
#include "Constants.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
constexpr float kHud = WORLD_H / 900.f;   // HUD sizes are tuned for a 900-unit-high reference

sf::Text makeText(const std::string& s, unsigned size, sf::Color fill) {
    sf::Text t;
    t.setFont(AssetManager::instance().font());
    t.setCharacterSize(size);
    t.setFillColor(fill);
    t.setString(s);
    return t;
}
}  // namespace

GameView::GameView(sf::RenderWindow& window) : m_window(window) {
    resize(window.getSize().x, window.getSize().y);
}

void GameView::resize(unsigned width, unsigned height) {
    m_view = sf::View(sf::FloatRect(0.f, 0.f, WORLD_W, WORLD_H));
    if (width == 0 || height == 0) return;
    // Letterbox: keep the 16:9 world undistorted.
    const float windowAspect = static_cast<float>(width) / static_cast<float>(height);
    const float worldAspect  = WORLD_W / WORLD_H;
    sf::FloatRect vp(0.f, 0.f, 1.f, 1.f);
    if (windowAspect > worldAspect) { vp.width = worldAspect / windowAspect;  vp.left = (1.f - vp.width) * 0.5f; }
    else                            { vp.height = windowAspect / worldAspect; vp.top  = (1.f - vp.height) * 0.5f; }
    m_view.setViewport(vp);
}

void GameView::clearEffects() {
    m_shakeFrames = 0;
    m_wake.clear();
    m_smoke.clear();
}

std::string GameView::actionLabel(int action) {
    if (!isValidAction(action)) return "";
    const DecodedAction a = decodeAction(action);
    // Plain ASCII: the Bangers font has no arrow glyphs, and sf::Text would decode UTF-8 bytes one by one.
    std::string s;
    switch (a.direction) {
        case 0: s = "UP"; break;
        case 1: s = "DOWN"; break;
        case 2: s = "LEFT"; break;
        case 3: s = "RIGHT"; break;
        default: s = "IDLE"; break;
    }
    if (a.sonar) s += " + X";
    else if (a.dash) s += " + SPACE";
    return s;
}

// ─── Cosmetic effects ─────────────────────────────────────────────────────────
void GameView::onTick(const Simulation& sim, const StepResult& r) {
    if (r.events & EvDashStarted) { m_shakeFrames = DASH_SHAKE_FRAMES; m_shakeIntensity = DASH_SHAKE_INTENSITY; }
    if (r.events & EvCollision) {
        m_shakeFrames = SHAKE_FRAMES_DEATH; m_shakeIntensity = SHAKE_INTENSITY_DEATH;
        if (r.lethalSprite == SpriteId::Octopus)
            m_smoke.emitToxicSmoke({r.lethalCenter.x, r.lethalCenter.y}, {0.f, 0.f}, 28);
    }
    const Rect b = sim.player().bounds();
    const sf::Vector2f rear(b.left, b.top + b.height * 0.5f);
    const Vec2 v = sim.player().velocity();
    m_wake.emitBubbles(rear, {v.x, v.y}, sim.player().isDashing() ? 3 : 1);
    m_wake.update(TICK_DT);
    m_smoke.update(TICK_DT);
}

void GameView::applyViewWithShake() {
    sf::View v = m_view;
    if (m_shakeFrames > 0) {
        --m_shakeFrames;
        const float ox = (static_cast<float>(m_fxRng.below(100)) / 50.f - 1.f) * m_shakeIntensity;
        const float oy = (static_cast<float>(m_fxRng.below(100)) / 50.f - 1.f) * m_shakeIntensity;
        v.setCenter(v.getCenter() + sf::Vector2f(ox, oy));
    }
    m_window.setView(v);
}

// ─── Frame ────────────────────────────────────────────────────────────────────
void GameView::render(const Simulation& sim, const std::string& overlay) {
    m_window.clear();
    applyViewWithShake();
    drawBackground();
    drawSprites(sim);
    m_wake.draw(m_window);
    m_smoke.draw(m_window);
    drawSonarRing(sim);
    if (m_debug) drawDebug(sim);
    drawHUD(sim);
    if (!overlay.empty()) drawActionBox(overlay);
    m_window.setView(m_view);
    m_window.display();
}

void GameView::drawBackground() {
    sf::VertexArray bg(sf::Quads, 4);
    bg[0] = sf::Vertex({0.f,     0.f},     sf::Color(0, 15, 60));
    bg[1] = sf::Vertex({WORLD_W, 0.f},     sf::Color(0, 15, 60));
    bg[2] = sf::Vertex({WORLD_W, WORLD_H}, sf::Color(0, 60, 120));
    bg[3] = sf::Vertex({0.f,     WORLD_H}, sf::Color(0, 60, 120));
    m_window.draw(bg);
}

void GameView::configureSprite(sf::Sprite& s, const DrawItem& item) const {
    s.setTexture(AssetManager::instance().texture(item.id));
    s.setOrigin(item.xf.origin.x, item.xf.origin.y);
    s.setPosition(item.xf.position.x, item.xf.position.y);
    s.setScale(item.xf.scale.x, item.xf.scale.y);
    s.setRotation(item.xf.rotationDeg);
}

void GameView::drawSprites(const Simulation& sim) {
    sim.collectDrawItems(m_items);
    for (const DrawItem& item : m_items) {
        sf::Sprite s;
        configureSprite(s, item);
        if (item.id == SpriteId::Submarine)
            s.setColor(sim.player().isDashing() ? sf::Color(229, 220, 255, 220) : sf::Color::White);
        m_window.draw(s);
    }
}

void GameView::drawSonarRing(const Simulation& sim) {
    if (!sim.sonarActive() || sim.sonarRadius() <= 0.f) return;
    const float radius = sim.sonarRadius();
    const float alpha  = 255.f * (1.f - radius / SONAR_MAX_RADIUS);
    const sf::Vector2f c(sim.sonarCenter().x, sim.sonarCenter().y);

    sf::CircleShape ring(radius);
    ring.setOrigin(radius, radius);
    ring.setPosition(c);
    ring.setFillColor(sf::Color::Transparent);
    ring.setOutlineColor(sf::Color(80, 220, 255, static_cast<sf::Uint8>(std::max(0.f, alpha))));
    ring.setOutlineThickness(3.f);
    m_window.draw(ring);
    if (radius > 20.f) {
        sf::CircleShape inner(radius - 12.f);
        inner.setOrigin(radius - 12.f, radius - 12.f);
        inner.setPosition(c);
        inner.setFillColor(sf::Color::Transparent);
        inner.setOutlineColor(sf::Color(40, 160, 255, static_cast<sf::Uint8>(std::max(0.f, alpha * 0.4f))));
        inner.setOutlineThickness(1.5f);
        m_window.draw(inner);
    }
}

// ─── HUD ──────────────────────────────────────────────────────────────────────
void GameView::drawHUD(const Simulation& sim) {
    const float barW = 70.f * kHud, barH = 12.f * kHud, barX = WORLD_W * 0.012f;
    const float yDash = WORLD_H * 0.012f, ySonar = yDash + barH + 8.f * kHud;

    auto bar = [&](float y, float ratio, sf::Color fillColor, const char* label) {
        sf::RectangleShape bg({barW, barH});
        bg.setPosition(barX, y);
        bg.setFillColor(sf::Color(40, 40, 40, 200));
        bg.setOutlineThickness(1.f);
        bg.setOutlineColor(sf::Color(100, 100, 100, 200));
        m_window.draw(bg);
        ratio = std::clamp(ratio, 0.f, 1.f);
        sf::RectangleShape fg({barW * ratio, barH});
        fg.setPosition(barX, y);
        fg.setFillColor(fillColor);
        m_window.draw(fg);
        sf::Text t = makeText(label, std::max(9u, static_cast<unsigned>(10.f * kHud)), sf::Color::White);
        t.setPosition(barX + 2.f, y - 1.f);
        m_window.draw(t);
    };

    const float dashRatio = 1.f - static_cast<float>(sim.player().dashCooldownTicks()) / DASH_COOLDOWN_TICKS;
    bar(yDash, dashRatio, dashRatio >= 1.f ? sf::Color(100, 255, 100) : sf::Color(255, 150, 50), "SPC");

    const float sonarRatio = sim.sonarActive() ? 0.f
        : 1.f - static_cast<float>(sim.sonarCooldownTicks()) / SONAR_COOLDOWN_TICKS;
    bar(ySonar, sonarRatio,
        sim.sonarActive() ? sf::Color(255, 50, 50) : (sonarRatio >= 1.f ? sf::Color(100, 255, 255) : sf::Color(255, 150, 50)), "X");

    const float textX = barX + barW + 15.f * kHud;
    const unsigned scoreSize = std::max(14u, static_cast<unsigned>(28.f * kHud));
    sf::Text score = makeText("Score: " + std::to_string(sim.score()), scoreSize, sf::Color::White);
    score.setOutlineColor(sf::Color(0, 0, 80));
    score.setOutlineThickness(2.f);
    score.setPosition(textX, WORLD_H * 0.012f);
    m_window.draw(score);

    const unsigned small = std::max(11u, static_cast<unsigned>(20.f * kHud));
    sf::Text sonar = makeText("", small, sf::Color(80, 255, 200, 210));
    if (sim.sonarActive()) {
        sonar.setFillColor(sf::Color(80, 200, 255));
        sonar.setString("X Sonar: ACTIVE");
    } else if (sim.sonarReady()) {
        sonar.setString("X Sonar: READY");
    } else {
        sonar.setFillColor(sf::Color(80, 200, 255, 210));
        sonar.setString("X Sonar: " + std::to_string(sim.sonarCooldownTicks() / TICKS_PER_SEC + 1) + "s");
    }
    sonar.setPosition(textX, WORLD_H * 0.012f + scoreSize + 4.f);
    m_window.draw(sonar);

    if (sim.grazeScore() > 0) {
        sf::Text graze = makeText("GRAZE  +" + std::to_string(sim.grazeScore()), std::max(13u, static_cast<unsigned>(20.f * kHud)), sf::Color(255, 230, 60));
        graze.setOutlineColor(sf::Color(80, 60, 0));
        graze.setOutlineThickness(1.5f);
        const sf::FloatRect gb = graze.getLocalBounds();
        graze.setOrigin(gb.width / 2.f, 0.f);
        graze.setPosition(WORLD_W / 2.f, WORLD_H * 0.012f);
        m_window.draw(graze);
    }

    sf::Text dbg = makeText(m_debug ? "DEBUG  [F3 off]" : "[F3] debug", std::max(11u, static_cast<unsigned>(14.f * kHud)),
                            m_debug ? sf::Color(255, 80, 80, 220) : sf::Color(120, 180, 180, 130));
    const sf::FloatRect db = dbg.getLocalBounds();
    dbg.setOrigin(db.width, 0.f);
    dbg.setPosition(WORLD_W - WORLD_W * 0.012f, WORLD_H * 0.012f);
    m_window.draw(dbg);

    sf::Text ctrl = makeText("SPACE: dash   X: sonar   P: pause   ESC: menu", std::max(11u, static_cast<unsigned>(14.f * kHud)),
                             sf::Color(120, 180, 220, 110));
    const sf::FloatRect cb = ctrl.getLocalBounds();
    ctrl.setOrigin(cb.width / 2.f, cb.height);
    ctrl.setPosition(WORLD_W / 2.f, WORLD_H - WORLD_H * 0.012f);
    m_window.draw(ctrl);

    if (m_metrics) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "FPS: %.1f\nLogic: %.3f ms\nReward/Step: %.2f\nTick: %d", m_fps, m_logicMs, m_lastReward, sim.tick());
        sf::Text t = makeText(buf, std::max(12u, static_cast<unsigned>(WORLD_H * 0.025f)), sf::Color(100, 255, 100));
        t.setOutlineColor(sf::Color::Black);
        t.setOutlineThickness(2.f);
        t.setPosition(WORLD_W * 0.02f, WORLD_H * 0.15f);
        m_window.draw(t);
    }
}

void GameView::drawActionBox(const std::string& text) {
    sf::Text t = makeText(text, std::max(16u, static_cast<unsigned>(24.f * kHud)), sf::Color(200, 200, 200, 180));
    const sf::FloatRect b = t.getLocalBounds();
    const float pad = 8.f;
    sf::RectangleShape box({b.width + pad * 2.f, b.height + pad * 2.f});
    box.setFillColor(sf::Color(30, 60, 100, 210));
    box.setOutlineThickness(2.f);
    box.setOutlineColor(sf::Color(100, 180, 255, 240));
    const float x = WORLD_W - b.width - pad * 3.f - 25.f;
    const float y = WORLD_H - b.height - pad * 3.f - 85.f;
    box.setPosition(x, y);
    t.setPosition(x + pad, y + pad);
    m_window.draw(box);
    m_window.draw(t);
}

// ─── Debug ────────────────────────────────────────────────────────────────────
void GameView::drawDebug(const Simulation& sim) {
    auto rect = [&](const Rect& r, sf::Color c, float thickness) {
        sf::RectangleShape s({r.width, r.height});
        s.setPosition(r.left, r.top);
        s.setFillColor(sf::Color::Transparent);
        s.setOutlineColor(c);
        s.setOutlineThickness(thickness);
        m_window.draw(s);
    };
    rect(sim.player().bounds(), sf::Color(255, 60, 60, 200), 2.f);
    rect(sim.player().grazeBounds(), sf::Color(255, 230, 0, 160), 1.5f);

    sim.collectDrawItems(m_items);
    for (const DrawItem& item : m_items) {
        if (item.id == SpriteId::Treasure) continue;
        const auto& hull = AssetManager::instance().hullUV(item.id);
        if (hull.empty()) continue;
        sf::Sprite s;
        configureSprite(s, item);
        const sf::Color c = item.id == SpriteId::Submarine ? sf::Color(80, 255, 80, 220) : sf::Color(255, 80, 80, 220);
        sf::VertexArray va(sf::LineStrip, hull.size() + 1);
        for (std::size_t i = 0; i <= hull.size(); ++i) {
            const sf::Vector2f& uv = hull[i % hull.size()];
            va[i] = sf::Vertex(s.getTransform().transformPoint(uv.x * item.xf.texW, uv.y * item.xf.texH), c);
        }
        m_window.draw(va);
    }
}

// ─── Overlays ─────────────────────────────────────────────────────────────────
void GameView::renderPauseOverlay(const Simulation& sim) {
    m_window.clear();
    m_window.setView(m_view);
    drawBackground();
    drawSprites(sim);
    sf::RectangleShape dim({WORLD_W, WORLD_H});
    dim.setFillColor(sf::Color(0, 0, 0, 160));
    m_window.draw(dim);
    sf::Text t = makeText("PAUSED\nPress P to resume | ESC to quit", std::max(24u, static_cast<unsigned>(52.f * kHud)), sf::Color::White);
    t.setOutlineColor(sf::Color::Black);
    t.setOutlineThickness(3.f);
    const sf::FloatRect b = t.getLocalBounds();
    t.setOrigin(b.width / 2.f, b.height / 2.f);
    t.setPosition(WORLD_W / 2.f, WORLD_H / 2.f);
    m_window.draw(t);
    m_window.display();
}

void GameView::showGameOver(int score, int grazeScore) {
    if (!m_window.isOpen()) return;
    m_shakeFrames = SHAKE_FRAMES_DEATH;
    m_shakeIntensity = SHAKE_INTENSITY_DEATH;
    sf::Text go = makeText("Game Over!\nScore: " + std::to_string(score) + "\nGraze bonus: " + std::to_string(grazeScore),
                           std::max(24u, static_cast<unsigned>(52.f * kHud)), sf::Color(255, 80, 80));
    go.setOutlineColor(sf::Color::Black);
    go.setOutlineThickness(3.f);
    const sf::FloatRect b = go.getLocalBounds();
    go.setOrigin(b.width / 2.f, b.height / 2.f);
    go.setPosition(WORLD_W / 2.f, WORLD_H / 2.f);
    for (int frame = 0; frame < 120; ++frame) {
        sf::Event e;
        while (m_window.pollEvent(e))
            if (e.type == sf::Event::Closed) { m_window.close(); return; }
        m_window.clear();
        applyViewWithShake();
        drawBackground();
        m_window.draw(go);
        m_window.setView(m_view);
        m_window.display();
        sf::sleep(sf::milliseconds(16));
    }
}
