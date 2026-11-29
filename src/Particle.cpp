#include "Particle.hpp"
#include <algorithm>

static constexpr float BUBBLE_LIFE      = 0.55f;
static constexpr float TOXIC_SMOKE_LIFE = 1.05f;

void ParticleEmitter::emitBubbles(sf::Vector2f origin, sf::Vector2f baseVel, int count) {
    for (int i = 0; i < count; ++i) {
        Particle p;
        p.pos    = origin;
        const float randY = (jitter() - 50.f) * 0.03f;
        p.vel    = sf::Vector2f(baseVel.x * 0.4f - 1.0f, baseVel.y * 0.3f + randY);
        p.alphaf = 190.f;
        p.life   = BUBBLE_LIFE * (0.6f + 0.4f * jitter() / 100.f);
        p.radius = 2.f + static_cast<float>(m_rng.below(4));
        p.kind   = Particle::Kind::Bubble;
        m_particles.push_back(p);
    }
}

void ParticleEmitter::emitToxicSmoke(sf::Vector2f origin, sf::Vector2f sourceVel, int count) {
    for (int i = 0; i < count; ++i) {
        Particle p;
        p.pos = origin;
        const float randX = (jitter() - 50.f) * 0.06f;
        const float randY = (jitter() - 50.f) * 0.04f;
        p.vel = sf::Vector2f(sourceVel.x * 0.25f + randX, sourceVel.y * 0.15f - 0.8f + randY);
        p.alphaf = 220.f;
        p.life   = TOXIC_SMOKE_LIFE * (0.7f + 0.5f * jitter() / 100.f);
        p.radius = 3.5f + static_cast<float>(m_rng.below(5));
        p.kind   = Particle::Kind::ToxicSmoke;
        m_particles.push_back(p);
    }
}

void ParticleEmitter::update(float dt) noexcept {
    for (auto& p : m_particles) {
        p.pos += p.vel * dt * 60.f;
        if (p.kind == Particle::Kind::ToxicSmoke) {
            p.vel.x *= 0.985f;
            p.vel.y -= 0.01f;
            p.radius += 0.08f;
            p.alphaf -= (255.f / TOXIC_SMOKE_LIFE) * dt;
        } else {
            p.vel.x -= 0.05f;
            p.alphaf -= (255.f / BUBBLE_LIFE) * dt;
        }
        p.life -= dt;
    }
    m_particles.erase(std::remove_if(m_particles.begin(), m_particles.end(),
                      [](const Particle& p) { return p.life <= 0.f || p.alphaf <= 0.f; }),
                      m_particles.end());
}

void ParticleEmitter::draw(sf::RenderWindow& window) const {
    for (const auto& p : m_particles) {
        sf::CircleShape circle(p.radius);
        circle.setOrigin(p.radius, p.radius);
        circle.setPosition(p.pos);
        const sf::Uint8 a = static_cast<sf::Uint8>(std::max(0.f, p.alphaf));
        circle.setFillColor(p.kind == Particle::Kind::ToxicSmoke ? sf::Color(18, 24, 20, a) : sf::Color(140, 210, 255, a));
        window.draw(circle);
    }
}
