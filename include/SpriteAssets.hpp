#pragma once
// Maps SpriteId to the PNG file. SFML-free; shared by the mask loader and the renderer.
#include "CollisionMask.hpp"
#include "Constants.hpp"

inline const char* spriteAssetPath(SpriteId id) {
    switch (id) {
        case SpriteId::Submarine: return ASSET_SUBMARINE;
        case SpriteId::Crab:      return ASSET_CRAB;
        case SpriteId::Fish:      return ASSET_FISH;
        case SpriteId::Octopus:   return ASSET_OCTOPUS;
        case SpriteId::Treasure:  return ASSET_TREASURE;
        case SpriteId::Urchin:    return ASSET_URCHIN;
        case SpriteId::Starfish:  return ASSET_STARFISH;
        default:                  return "";
    }
}
