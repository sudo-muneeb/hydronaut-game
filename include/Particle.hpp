#pragma once
// Cosmetic particles (bubble wake, toxic smoke). Front-end only: they never
// influence the simulation, and use their own RNG so they cannot perturb it.
#include <SFML/Graphics.hpp>
#include <vector>
#include "Rng.hpp"

struct Particle {
    enum class Kind { Bubble, ToxicSmoke };
    sf::Vector2f pos, vel;
    float        alphaf = 0.f;   // 0..255
    float        life   = 0.f;   // seconds remaining
    float        radius = 0.f;
    Kind         kind   = Kind::Bubble;
};

class ParticleEmitter {
public:
    explicit ParticleEmitter(std::uint64_t seed = 12345) : m_rng(seed) {}
    void emitBubbles(sf::Vector2f origin, sf::Vector2f baseVel, int count = 1);
    void emitToxicSmoke(sf::Vector2f origin, sf::Vector2f sourceVel, int count = 1);
    void update(float dt) noexcept;      // dt in seconds
    void draw(sf::RenderWindow& window) const;
    void clear() noexcept { m_particles.clear(); }
private:
    float jitter() { return static_cast<float>(m_rng.below(100)); }
    std::vector<Particle> m_particles;
    Rng m_rng;
};
