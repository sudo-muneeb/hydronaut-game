// make_test_model OUT.bin [seed]
// Writes a seeded random (untrained) schema-3 native model. Tests use it when they need
// *a* valid model (play smoke tests, format checks), never as evidence of learning.
#include "NativeDQN.hpp"
#include "Rng.hpp"

#include <cmath>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) { std::cerr << "usage: make_test_model OUT.bin [seed]\n"; return 2; }
    Rng rng(argc == 3 ? std::stoull(argv[2]) : 12345);
    auto fill = [&](std::vector<float>& v, std::size_t n, float scale) {
        v.resize(n);
        for (float& x : v) x = (rng.uniform01() * 2.f - 1.f) * scale;   // uniform, like a PyTorch Linear init
    };
    NativeDQN::Parameters p;
    fill(p.w1, NativeDQN::HiddenDim * NativeDQN::InputDim, 1.f / std::sqrt(float(NativeDQN::InputDim)));
    fill(p.b1, NativeDQN::HiddenDim, 0.1f);
    fill(p.w2, NativeDQN::HiddenDim * NativeDQN::HiddenDim, 1.f / std::sqrt(float(NativeDQN::HiddenDim)));
    fill(p.b2, NativeDQN::HiddenDim, 0.1f);
    fill(p.w3, NativeDQN::ActionDim * NativeDQN::HiddenDim, 1.f / std::sqrt(float(NativeDQN::HiddenDim)));
    fill(p.b3, NativeDQN::ActionDim, 0.1f);
    try {
        NativeDQN::save_model(argv[1], p);   // current schema
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
    std::cout << "wrote " << argv[1] << "\n";
    return 0;
}
