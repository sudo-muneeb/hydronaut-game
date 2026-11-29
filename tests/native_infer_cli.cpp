// native_infer_cli MODEL.bin < states.txt
// Reads one state (56 floats for a schema-3 model) per line, prints the 15 Q-values (9 significant
// digits, round-trippable) and the chosen action. Used by verify_format.py to
// cross-check NativeDQN against an independent Python/numpy implementation.
#include "NativeDQN.hpp"
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: native_infer_cli MODEL.bin < states\n"; return 2; }
    try {
        NativeDQN m; m.load_model(argv[1]);
        std::string line;
        while (std::getline(std::cin, line)) {
            std::istringstream is(line);
            std::vector<float> s; float v;
            while (is >> v) s.push_back(v);
            if (s.empty()) continue;
            const auto q = m.q_values(s);
            for (float x : q) std::printf("%.9g ", x);
            std::printf("%d\n", NativeDQN::argmax(q));
        }
    } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
    return 0;
}
