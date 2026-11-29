#pragma once
#include <SFML/Graphics.hpp>
#include <SFML/Audio.hpp>
#include <string>
#include <vector>

#include "CollisionMask.hpp"

// ─── Asset manager (front-end only) ───────────────────────────────────────────
// Loads the font and the sprite textures (needs a GL context, so a window must
// exist) and exposes the CPU-side collision MaskLibrary the Simulation uses.
// Also pre-computes each sprite's convex hull of non-transparent pixels, used
// only by the F3 debug overlay.
//
// Headless tools do not use this class: they call loadMaskLibrary() directly.
class AssetManager {
public:
    static AssetManager& instance();

    AssetManager(const AssetManager&)            = delete;
    AssetManager& operator=(const AssetManager&) = delete;

    // Idempotent. `assetRoot` contains the "assets/" directory.
    void loadAll(const std::string& assetRoot = ".");

    sf::Font&          font();
    sf::Texture&       texture(SpriteId id);
    const MaskLibrary& masks() const { return m_masks; }

    // Normalised UV [0,1] convex hull (CCW) of the non-transparent region.
    const std::vector<sf::Vector2f>& hullUV(SpriteId id) const;

private:
    AssetManager() = default;
    static std::vector<sf::Vector2f> convexHull(std::vector<sf::Vector2f> pts);
    void computeHull(SpriteId id);

    bool        m_loaded = false;
    sf::Font    m_font;
    sf::Texture m_textures[kSpriteCount];
    MaskLibrary m_masks;
    std::vector<sf::Vector2f> m_hulls[kSpriteCount];
};
