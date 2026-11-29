#pragma once
// ─── MaskLoader.hpp ───────────────────────────────────────────────────────────
// Builds the collision MaskLibrary from the sprite PNGs.
//
// Uses sf::Image purely as a PNG decoder. It never creates a window, an OpenGL
// context or a texture, so it works without a display server (training, evaluation,
// CI). It is the only SFML dependency of the headless tools; the Simulation itself
// does not include any SFML header.
#include "CollisionMask.hpp"
#include <string>

// `assetRoot` is the directory that contains the "assets/" folder (default: the
// current directory). Throws std::runtime_error if a sprite cannot be loaded.
MaskLibrary loadMaskLibrary(const std::string& assetRoot = ".");
