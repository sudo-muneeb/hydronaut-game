#pragma once
// ─── CollisionMask.hpp ────────────────────────────────────────────────────────
// Per-sprite alpha masks and the pixel-perfect overlap test, with no SFML types.
// The algorithm (broad-phase AABB, then every 2nd pixel of the overlap region,
// alpha > 12 on both sprites) is the one the game always used.
#include "Geometry.hpp"
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

enum class SpriteId : int { Submarine = 0, Crab, Fish, Octopus, Treasure, Urchin, Starfish, Count };
constexpr int kSpriteCount = static_cast<int>(SpriteId::Count);

struct CollisionMask {
    int w = 0, h = 0;
    std::vector<std::uint8_t> alpha;   // row-major, w*h
    std::uint8_t at(int x, int y) const { return alpha[static_cast<std::size_t>(y) * w + x]; }
};

class MaskLibrary {
public:
    static constexpr std::uint8_t kAlphaThreshold = 12;

    void set(SpriteId id, CollisionMask m) { m_masks[static_cast<int>(id)] = std::move(m); }
    const CollisionMask& get(SpriteId id) const { return m_masks[static_cast<int>(id)]; }
    bool complete() const {
        for (const auto& m : m_masks) if (m.w <= 0 || m.h <= 0 || m.alpha.size() != static_cast<std::size_t>(m.w) * m.h) return false;
        return true;
    }
    // Fully opaque rectangles of the given sizes (unit tests that need no assets).
    static MaskLibrary solid(int w, int h) {
        MaskLibrary lib;
        for (int i = 0; i < kSpriteCount; ++i)
            lib.set(static_cast<SpriteId>(i), CollisionMask{w, h, std::vector<std::uint8_t>(static_cast<std::size_t>(w) * h, 255)});
        return lib;
    }
private:
    std::array<CollisionMask, kSpriteCount> m_masks{};
};

// Pixel-perfect overlap of two transformed sprites (see SpriteBounds.hpp history).
inline bool pixelPerfectOverlap(const SpriteXform& a, const CollisionMask& ma,
                                const SpriteXform& b, const CollisionMask& mb,
                                unsigned step = 2,
                                std::uint8_t threshold = MaskLibrary::kAlphaThreshold) noexcept {
    Rect overlap;
    const Rect boundsA = a.globalBounds();
    const Rect boundsB = b.globalBounds();
    if (!boundsA.intersects(boundsB, &overlap)) return false;
    if (ma.w == 0 || ma.h == 0 || mb.w == 0 || mb.h == 0) return false;

    const Transform2D invA = a.transform().inverse();
    const Transform2D invB = b.transform().inverse();

    const int left   = static_cast<int>(overlap.left);
    const int top    = static_cast<int>(overlap.top);
    const int right  = static_cast<int>(overlap.left + overlap.width) + 1;
    const int bottom = static_cast<int>(overlap.top + overlap.height) + 1;

    for (int py = top; py < bottom; py += static_cast<int>(step)) {
        for (int px = left; px < right; px += static_cast<int>(step)) {
            const float wx = static_cast<float>(px) + 0.5f, wy = static_cast<float>(py) + 0.5f;
            const Vec2 la = invA.apply(wx, wy);
            const int xa = static_cast<int>(la.x), ya = static_cast<int>(la.y);
            if (xa < 0 || ya < 0 || xa >= ma.w || ya >= ma.h) continue;
            if (ma.at(xa, ya) <= threshold) continue;
            const Vec2 lb = invB.apply(wx, wy);
            const int xb = static_cast<int>(lb.x), yb = static_cast<int>(lb.y);
            if (xb < 0 || yb < 0 || xb >= mb.w || yb >= mb.h) continue;
            if (mb.at(xb, yb) <= threshold) continue;
            return true;
        }
    }
    return false;
}
