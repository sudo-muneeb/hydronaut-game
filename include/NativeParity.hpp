#pragma once
// ─── NativeParity.hpp ─────────────────────────────────────────────────────────
// Development/verification helpers (used by export_hydronaut_model and
// test_native_parity). Standard C++ only; not part of the shipped game.
//
// Why this exists: comparing two FP32 implementations of the same network with a
// fixed absolute tolerance is only meaningful when the Q-values are of moderate
// size. Different (equally valid) summation orders give results that differ by a
// few ULPs of the *intermediate sums*, and for a trained DQN whose activations
// reach ~1e4 one ULP is ~1e-3. These helpers provide
//
//   forwardF64()        the exact network function (float64 arithmetic on the
//                       float32 weights/inputs): ground truth for either side
//   forwardErrorBound() a rigorous bound on |fl32(Q) - Q_exact| that holds for
//                       ANY summation order (sequential, blocked, SIMD, FMA)
//
// so a comparison can distinguish "different rounding" from "different network".
// Bound (Higham, "Accuracy and Stability of Numerical Algorithms", Eq. 3.5):
//   |fl(sum_i w_i x_i + b) - (sum_i w_i x_i + b)| <= gamma_{n+1} (sum_i |w_i x_i| + |b|),
//   gamma_k = k*u / (1 - k*u), u = 2^-24, propagated layer by layer; ReLU is
// 1-Lipschitz so it never amplifies the propagated error.
#include "NativeDQN.hpp"
#include <array>
#include <cmath>
#include <vector>

namespace NativeParity {

constexpr double kUnitRoundoff = 5.9604644775390625e-8;   // 2^-24 (float32)

inline double gamma(std::size_t k) {
    const double ku = static_cast<double>(k) * kUnitRoundoff;
    return ku / (1.0 - ku);
}

struct Forward {
    std::array<double, NativeDQN::ActionDim> q;       // exact Q (float64 arithmetic)
    std::array<double, NativeDQN::ActionDim> bound;   // |fp32 result - q| <= bound, any summation order
    std::array<double, NativeDQN::ActionDim> scale;   // sum_i |w_i h_i| + |b| (magnitude of the sums)
};

// One dense layer in float64, plus propagated rounding-error bound.
//   in/inErr : exact input activations and bound on their error (0 for the state)
inline void layer(const std::vector<float>& w, const std::vector<float>& b,
                  const std::vector<double>& in, const std::vector<double>& inErr,
                  std::size_t outDim, bool relu,
                  std::vector<double>& out, std::vector<double>& outErr,
                  std::vector<double>* scaleOut = nullptr) {
    const std::size_t inDim = in.size();
    const double g = gamma(inDim + 1);
    out.assign(outDim, 0.0);
    outErr.assign(outDim, 0.0);
    if (scaleOut) scaleOut->assign(outDim, 0.0);
    for (std::size_t o = 0; o < outDim; ++o) {
        double sum = b[o], mag = std::abs(static_cast<double>(b[o])), prop = 0.0;
        for (std::size_t i = 0; i < inDim; ++i) {
            const double wi = w[o * inDim + i];
            sum  += wi * in[i];
            mag  += std::abs(wi) * (std::abs(in[i]) + inErr[i]);   // |computed input| <= |exact| + err
            prop += std::abs(wi) * inErr[i];
        }
        out[o]    = (relu && sum < 0.0) ? 0.0 : sum;
        outErr[o] = g * mag + prop;
        if (scaleOut) (*scaleOut)[o] = mag;
    }
}

inline Forward forward(const NativeDQN::Parameters& p, const float* x) {
    std::vector<double> in(x, x + p.inputDim), e0(p.inputDim, 0.0);
    std::vector<double> h1, e1, h2, e2, q, eq, sq;
    layer(p.w1, p.b1, in, e0, NativeDQN::HiddenDim, true,  h1, e1);
    layer(p.w2, p.b2, h1, e1, NativeDQN::HiddenDim, true,  h2, e2);
    layer(p.w3, p.b3, h2, e2, NativeDQN::ActionDim, false, q,  eq, &sq);
    Forward f;
    for (std::size_t i = 0; i < NativeDQN::ActionDim; ++i) { f.q[i] = q[i]; f.bound[i] = eq[i]; f.scale[i] = sq[i]; }
    return f;
}

} // namespace NativeParity
