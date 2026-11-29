// Probe of the ORIGINAL code: Q-value magnitudes of the ORIGINAL checkpoint (a copy) on real
// states of the ORIGINAL game, greedy policy, training-style 4-8 frame holds.
#include <SFML/Graphics.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include "AssetManager.hpp"
#include "Level1.hpp"
#include "Level2.hpp"
#include "Level3.hpp"
#include "DQNAgent.hpp"
int main() {
    sf::RenderWindow window(sf::VideoMode(1920, 1080), "q", sf::Style::Close);
    window.setVisible(false);
    AssetManager::instance().loadAll();
    DQNAgent agent; agent.load_model("ckpt_copy.pt"); agent.setEpsilon(0.f);
    const sf::Vector2u size(1920, 1080);
    for (int level = 1; level <= 3; ++level) {
        std::unique_ptr<SimulationEnvironment> env;
        if (level == 1) env = std::make_unique<Level1>(window); else if (level == 2) env = std::make_unique<Level2>(window); else env = std::make_unique<Level3>(window);
        env->setTrainingMode(true); env->setVirtualSize(size);
        std::vector<double> maxQ; double framesTotal = 0, rewardTotal = 0; int treas = 0;
        for (int ep = 0; ep < 6; ++ep) {
            std::srand(100 + ep); std::mt19937 rng(ep); std::uniform_int_distribution<int> hold(4, 8);
            auto s = env->reset(size); int hl = 0, a = 0;
            for (int f = 0; f < 3000; ++f) {
                if (hl == 0) { auto q = agent.predict_q_values(s); maxQ.push_back(*std::max_element(q.begin(), q.end())); a = agent.choose_action(s); hl = hold(rng); }
                float r; bool d; s = env->step(a, r, d); --hl; rewardTotal += r; ++framesTotal; if (r > 50) ++treas; if (d) break;
            }
        }
        std::sort(maxQ.begin(), maxQ.end());
        double mean = 0; for (double v : maxQ) mean += v; mean /= maxQ.size();
        printf("ORIGINAL ckpt, original game, level %d: decisions %zu | max_a Q: mean %.1f  median %.1f  p99 %.1f  max %.1f  min %.1f | frames %.0f reward %.0f treasures %d\n",
               level, maxQ.size(), mean, maxQ[maxQ.size()/2], maxQ[(size_t)(maxQ.size()*0.99)], maxQ.back(), maxQ.front(), framesTotal, rewardTotal, treas);
    }
}
