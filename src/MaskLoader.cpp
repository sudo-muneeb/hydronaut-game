#include "MaskLoader.hpp"
#include "SpriteAssets.hpp"

#include <SFML/Graphics/Image.hpp>
#include <stdexcept>

MaskLibrary loadMaskLibrary(const std::string& assetRoot) {
    MaskLibrary lib;
    for (int i = 0; i < kSpriteCount; ++i) {
        const SpriteId id = static_cast<SpriteId>(i);
        std::string path = spriteAssetPath(id);
        if (!assetRoot.empty() && assetRoot != ".") path = assetRoot + "/" + path;
        sf::Image img;
        if (!img.loadFromFile(path)) throw std::runtime_error("Failed to load sprite image: " + path);
        const sf::Vector2u sz = img.getSize();
        CollisionMask m;
        m.w = static_cast<int>(sz.x);
        m.h = static_cast<int>(sz.y);
        m.alpha.resize(static_cast<std::size_t>(m.w) * m.h);
        const sf::Uint8* rgba = img.getPixelsPtr();
        for (std::size_t p = 0; p < m.alpha.size(); ++p) m.alpha[p] = rgba[p * 4 + 3];
        lib.set(id, std::move(m));
    }
    return lib;
}
