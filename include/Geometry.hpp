#pragma once
// ─── Geometry.hpp ─────────────────────────────────────────────────────────────
// SFML-free 2-D primitives for the simulation core.
//
// Transform2D reproduces sf::Transformable / sf::Transform / sf::FloatRect
// arithmetic operation-for-operation (float32), so collision results are the
// same as the original SFML sprite-based implementation. tests/test_collision_
// parity.cpp checks this against real sf::Sprite objects.
#include <algorithm>
#include <cmath>

struct Vec2 {
    float x = 0.f, y = 0.f;
    Vec2() = default;
    constexpr Vec2(float x_, float y_) : x(x_), y(y_) {}
    Vec2  operator+(Vec2 o) const { return {x + o.x, y + o.y}; }
    Vec2  operator-(Vec2 o) const { return {x - o.x, y - o.y}; }
    Vec2  operator*(float s) const { return {x * s, y * s}; }
    Vec2& operator+=(Vec2 o) { x += o.x; y += o.y; return *this; }
    bool  operator==(Vec2 o) const { return x == o.x && y == o.y; }
    float length() const { return std::sqrt(x * x + y * y); }
};

struct Rect {
    float left = 0.f, top = 0.f, width = 0.f, height = 0.f;
    Vec2 center() const { return {left + width * 0.5f, top + height * 0.5f}; }

    // Same semantics as sf::FloatRect::intersects: touching edges do NOT intersect.
    bool intersects(const Rect& o, Rect* out = nullptr) const {
        const float r1MinX = std::min(left, left + width),  r1MaxX = std::max(left, left + width);
        const float r1MinY = std::min(top, top + height),   r1MaxY = std::max(top, top + height);
        const float r2MinX = std::min(o.left, o.left + o.width), r2MaxX = std::max(o.left, o.left + o.width);
        const float r2MinY = std::min(o.top, o.top + o.height),  r2MaxY = std::max(o.top, o.top + o.height);
        const float il = std::max(r1MinX, r2MinX), it = std::max(r1MinY, r2MinY);
        const float ir = std::min(r1MaxX, r2MaxX), ib = std::min(r1MaxY, r2MaxY);
        if (il < ir && it < ib) {
            if (out) *out = Rect{il, it, ir - il, ib - it};
            return true;
        }
        if (out) *out = Rect{};
        return false;
    }
    Rect inflated(float d) const { return {left - d, top - d, width + 2.f * d, height + 2.f * d}; }
};

// 2x3 affine matrix [a00 a01 a02; a10 a11 a12].
struct Transform2D {
    float a00 = 1.f, a01 = 0.f, a02 = 0.f;
    float a10 = 0.f, a11 = 1.f, a12 = 0.f;

    Vec2 apply(float x, float y) const {
        return {a00 * x + a01 * y + a02, a10 * x + a11 * y + a12};
    }
    Vec2 apply(Vec2 p) const { return apply(p.x, p.y); }

    // sf::Transform::getInverse (the bottom row is always 0 0 1 here).
    Transform2D inverse() const {
        const float det = a00 * a11 - a10 * a01;
        if (det == 0.f) return Transform2D{};
        Transform2D r;
        r.a00 =  a11 / det;
        r.a01 = -a01 / det;
        r.a02 = (a12 * a01 - a11 * a02) / det;
        r.a10 = -a10 / det;
        r.a11 =  a00 / det;
        r.a12 = (a10 * a02 - a12 * a00) / det;
        return r;
    }

    // sf::Transform::transformRect: bounding box of the four transformed corners.
    Rect applyRect(const Rect& r) const {
        const Vec2 p[4] = {apply(r.left, r.top), apply(r.left, r.top + r.height),
                           apply(r.left + r.width, r.top), apply(r.left + r.width, r.top + r.height)};
        float l = p[0].x, t = p[0].y, rr = p[0].x, b = p[0].y;
        for (int i = 1; i < 4; ++i) {
            l = std::min(l, p[i].x);  rr = std::max(rr, p[i].x);
            t = std::min(t, p[i].y);  b = std::max(b, p[i].y);
        }
        return {l, t, rr - l, b - t};
    }
};

// Everything needed to place a sprite: same fields as sf::Transformable.
// The sprite's local rectangle is (0, 0, texW, texH); `origin` is in local pixels.
struct SpriteXform {
    Vec2  position;
    Vec2  scale{1.f, 1.f};
    Vec2  origin;
    float rotationDeg = 0.f;
    int   texW = 0, texH = 0;

    // sf::Transformable::getTransform
    Transform2D transform() const {
        // sf::Transformable::setRotation normalises the angle into [0, 360).
        float rot = static_cast<float>(std::fmod(rotationDeg, 360.f));
        if (rot < 0) rot += 360.f;
        const float angle  = -rot * 3.141592654f / 180.f;
        const float cosine = std::cos(angle);
        const float sine   = std::sin(angle);
        const float sxc = scale.x * cosine, syc = scale.y * cosine;
        const float sxs = scale.x * sine,   sys = scale.y * sine;
        const float tx  = -origin.x * sxc - origin.y * sys + position.x;
        const float ty  =  origin.x * sxs - origin.y * syc + position.y;
        Transform2D t;
        t.a00 = sxc;  t.a01 = sys;  t.a02 = tx;
        t.a10 = -sxs; t.a11 = syc;  t.a12 = ty;
        return t;
    }
    // sf::Sprite::getGlobalBounds
    Rect globalBounds() const {
        return transform().applyRect(Rect{0.f, 0.f, static_cast<float>(texW), static_cast<float>(texH)});
    }
};
