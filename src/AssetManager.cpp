#include "AssetManager.hpp"
#include "MaskLoader.hpp"
#include "SpriteAssets.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

AssetManager& AssetManager::instance() {
    static AssetManager inst;
    return inst;
}

// ─── Andrew's monotone-chain convex hull ──────────────────────────────────────
std::vector<sf::Vector2f> AssetManager::convexHull(std::vector<sf::Vector2f> pts) {
    int n = static_cast<int>(pts.size());
    if (n < 3) return pts;
    std::sort(pts.begin(), pts.end(), [](const sf::Vector2f& a, const sf::Vector2f& b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    pts.erase(std::unique(pts.begin(), pts.end(), [](const sf::Vector2f& a, const sf::Vector2f& b) {
        return std::abs(a.x - b.x) < 0.5f && std::abs(a.y - b.y) < 0.5f;
    }), pts.end());
    n = static_cast<int>(pts.size());
    if (n < 3) return pts;

    auto cross = [](const sf::Vector2f& O, const sf::Vector2f& A, const sf::Vector2f& B) {
        return (A.x - O.x) * (B.y - O.y) - (A.y - O.y) * (B.x - O.x);
    };
    std::vector<sf::Vector2f> hull;
    hull.reserve(2 * n);
    for (int i = 0; i < n; ++i) {
        while (hull.size() >= 2 && cross(hull[hull.size() - 2], hull[hull.size() - 1], pts[i]) <= 0) hull.pop_back();
        hull.push_back(pts[i]);
    }
    const int lower = static_cast<int>(hull.size()) + 1;
    for (int i = n - 2; i >= 0; --i) {
        while (static_cast<int>(hull.size()) >= lower && cross(hull[hull.size() - 2], hull[hull.size() - 1], pts[i]) <= 0) hull.pop_back();
        hull.push_back(pts[i]);
    }
    hull.pop_back();
    return hull;
}

void AssetManager::computeHull(SpriteId id) {
    const CollisionMask& m = m_masks.get(id);
    std::vector<sf::Vector2f> pts;
    constexpr int STEP = 4;
    for (int y = 0; y < m.h; y += STEP)
        for (int x = 0; x < m.w; x += STEP)
            if (m.at(x, y) > MaskLibrary::kAlphaThreshold)
                pts.push_back({static_cast<float>(x) / m.w, static_cast<float>(y) / m.h});
    m_hulls[static_cast<int>(id)] = convexHull(std::move(pts));
}

void AssetManager::loadAll(const std::string& assetRoot) {
    if (m_loaded) return;
    const std::string prefix = (assetRoot.empty() || assetRoot == ".") ? "" : assetRoot + "/";
    if (!m_font.loadFromFile(prefix + ASSET_FONT))
        throw std::runtime_error(std::string("Failed to load font: ") + prefix + ASSET_FONT);

    m_masks = loadMaskLibrary(assetRoot);   // the simulation's collision data, decoded from the PNGs
    for (int i = 0; i < kSpriteCount; ++i) {
        const SpriteId id = static_cast<SpriteId>(i);
        const std::string path = prefix + spriteAssetPath(id);
        if (!m_textures[i].loadFromFile(path)) throw std::runtime_error("Failed to load texture: " + path);
        m_textures[i].setSmooth(true);
        computeHull(id);
    }
    m_loaded = true;
}

sf::Font& AssetManager::font() { return m_font; }

sf::Texture& AssetManager::texture(SpriteId id) { return m_textures[static_cast<int>(id)]; }

const std::vector<sf::Vector2f>& AssetManager::hullUV(SpriteId id) const { return m_hulls[static_cast<int>(id)]; }
