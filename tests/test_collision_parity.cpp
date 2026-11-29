// ─── test_collision_parity ───────────────────────────────────────────────────
// The simulation no longer uses sf::Sprite for collisions. This test proves the SFML-free
// geometry and pixel-perfect overlap give the SAME answers as the original SFML code
// (reproduced verbatim below from the old include/SpriteBounds.hpp) on the real sprites:
//   * sprite global bounds: bit-identical floats (position, scale, origin, rotation)
//   * pixel-perfect overlap: identical booleans
// No window or GL context is created (sf::Sprite without a texture only needs a texture rect).
#include <SFML/Graphics.hpp>

#include "CollisionMask.hpp"
#include "MaskLoader.hpp"
#include "Rng.hpp"
#include "SpriteAssets.hpp"
#include "TestUtil.hpp"

#include <cstring>
#include <map>

namespace {
// ── original implementation, unchanged ───────────────────────────────────────
bool legacyPixelPerfectOverlap(const sf::Sprite& a, const sf::Image& imgA, const sf::Sprite& b, const sf::Image& imgB,
                               unsigned step = 2, sf::Uint8 threshold = 12) {
    sf::FloatRect overlap;
    if (!a.getGlobalBounds().intersects(b.getGlobalBounds(), overlap)) return false;
    const sf::Vector2u szA = imgA.getSize(), szB = imgB.getSize();
    if (szA.x == 0 || szA.y == 0 || szB.x == 0 || szB.y == 0) return false;
    const sf::Transform invA = a.getInverseTransform(), invB = b.getInverseTransform();
    const sf::IntRect trA = a.getTextureRect(), trB = b.getTextureRect();
    const int left = static_cast<int>(overlap.left), top = static_cast<int>(overlap.top);
    const int right = static_cast<int>(overlap.left + overlap.width) + 1, bottom = static_cast<int>(overlap.top + overlap.height) + 1;
    for (int py = top; py < bottom; py += static_cast<int>(step)) {
        for (int px = left; px < right; px += static_cast<int>(step)) {
            const sf::Vector2f world(static_cast<float>(px) + 0.5f, static_cast<float>(py) + 0.5f);
            const sf::Vector2f lA = invA.transformPoint(world);
            const int xA = trA.left + static_cast<int>(lA.x), yA = trA.top + static_cast<int>(lA.y);
            if (xA < 0 || yA < 0 || xA >= static_cast<int>(szA.x) || yA >= static_cast<int>(szA.y)) continue;
            if (imgA.getPixel(xA, yA).a <= threshold) continue;
            const sf::Vector2f lB = invB.transformPoint(world);
            const int xB = trB.left + static_cast<int>(lB.x), yB = trB.top + static_cast<int>(lB.y);
            if (xB < 0 || yB < 0 || xB >= static_cast<int>(szB.x) || yB >= static_cast<int>(szB.y)) continue;
            if (imgB.getPixel(xB, yB).a <= threshold) continue;
            return true;
        }
    }
    return false;
}

sf::Sprite makeSfSprite(const SpriteXform& x) {
    sf::Sprite s;
    s.setTextureRect(sf::IntRect(0, 0, x.texW, x.texH));
    s.setOrigin(x.origin.x, x.origin.y);
    s.setPosition(x.position.x, x.position.y);
    s.setScale(x.scale.x, x.scale.y);
    s.setRotation(x.rotationDeg);
    return s;
}

bool sameBits(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }

void testParity() {
    const MaskLibrary masks = loadMaskLibrary(".");
    CHECK(masks.complete());
    std::map<SpriteId, sf::Image> images;
    for (int i = 0; i < kSpriteCount; ++i) {
        sf::Image img;
        CHECK(img.loadFromFile(spriteAssetPath(static_cast<SpriteId>(i))));
        images[static_cast<SpriteId>(i)] = img;
        // the mask is exactly the alpha channel of the PNG
        const CollisionMask& m = masks.get(static_cast<SpriteId>(i));
        CHECK(m.w == static_cast<int>(img.getSize().x) && m.h == static_cast<int>(img.getSize().y));
        bool alphaSame = true;
        for (int y = 0; y < m.h && alphaSame; ++y)
            for (int x = 0; x < m.w; ++x) if (m.at(x, y) != img.getPixel(x, y).a) { alphaSame = false; break; }
        CHECK(alphaSame);
    }

    const SpriteId others[] = {SpriteId::Urchin, SpriteId::Crab, SpriteId::Fish, SpriteId::Octopus, SpriteId::Starfish, SpriteId::Treasure};
    Rng rng(2024);
    long trials = 0, hits = 0, boundsMismatch = 0, overlapMismatch = 0;
    for (SpriteId other : others) {
        const CollisionMask& om = masks.get(other);
        const CollisionMask& pm = masks.get(SpriteId::Submarine);
        for (int t = 0; t < 12000; ++t) {
            SpriteXform p;
            p.texW = pm.w; p.texH = pm.h;
            const float ps = (WORLD_H * 0.1f) / pm.h;
            p.scale = {ps, ps};
            p.position = {rng.uniform01() * (WORLD_W - 200.f), rng.uniform01() * (WORLD_H - 120.f)};

            SpriteXform o;
            o.texW = om.w; o.texH = om.h;
            const float os = (WORLD_H * (other == SpriteId::Treasure ? 0.07f : 0.15f)) / om.h;
            o.scale = {os * (0.7f + 0.6f * rng.uniform01()), os};            // also non-uniform scales
            if (other == SpriteId::Starfish) o.origin = {om.w * 0.5f, om.h * 0.5f};
            o.rotationDeg = (other == SpriteId::Starfish || (t & 1)) ? rng.uniform01() * 720.f - 360.f : 0.f;
            // near the player half of the time so that both outcomes are well represented
            const float spread = (t & 2) ? 260.f : 900.f;
            o.position = {p.position.x + (rng.uniform01() - 0.5f) * spread, p.position.y + (rng.uniform01() - 0.5f) * spread};

            const sf::Sprite sp = makeSfSprite(p), so = makeSfSprite(o);
            const sf::FloatRect fb = so.getGlobalBounds(), pb = sp.getGlobalBounds();
            const Rect mb = o.globalBounds(), mpb = p.globalBounds();
            const bool bb = sameBits(fb.left, mb.left) && sameBits(fb.top, mb.top) && sameBits(fb.width, mb.width) && sameBits(fb.height, mb.height) &&
                            sameBits(pb.left, mpb.left) && sameBits(pb.top, mpb.top) && sameBits(pb.width, mpb.width) && sameBits(pb.height, mpb.height);
            if (!bb) ++boundsMismatch;

            const bool legacy = legacyPixelPerfectOverlap(sp, images[SpriteId::Submarine], so, images[other]);
            const bool mine   = pixelPerfectOverlap(p, pm, o, om);
            if (legacy != mine) ++overlapMismatch;
            hits += legacy;
            ++trials;

            // intersects() has SFML's strict (touching edges do not count) semantics
            sf::FloatRect ov;
            const bool sfi = pb.intersects(fb, ov);
            Rect mov;
            CHECK(sfi == mpb.intersects(mb, &mov));
        }
    }
    std::cout << "  " << trials << " trials, " << hits << " real pixel overlaps, bounds mismatches " << boundsMismatch
              << ", overlap mismatches " << overlapMismatch << "\n";
    CHECK(hits > 2000);                 // the test must exercise both outcomes
    CHECK(trials - hits > 2000);
    CHECK(boundsMismatch == 0);
    CHECK(overlapMismatch == 0);
}
}  // namespace

int main() { return runTests({{"SFML-free collision == original SFML collision (real sprites)", testParity}}); }
