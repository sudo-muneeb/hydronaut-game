// Baseline benchmark of the ORIGINAL code (HEAD at session start): env step rate,
// replay sampling and DQN learn() update rate. Run under xvfb in a scratch dir.
#include <SFML/Graphics.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include "AssetManager.hpp"
#include "Level1.hpp"
#include "Level2.hpp"
#include "Level3.hpp"
#include "DQNAgent.hpp"
#include "ReplayBuffer.hpp"

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

int main() {
    sf::RenderWindow window(sf::VideoMode(1920, 1080), "bench", sf::Style::Close);
    window.setVisible(false);
    window.setFramerateLimit(0);
    AssetManager::instance().loadAll();
    const sf::Vector2u size(1920, 1080);

    std::unique_ptr<SimulationEnvironment> envs[3];
    envs[0] = std::make_unique<Level1>(window);
    envs[1] = std::make_unique<Level2>(window);
    envs[2] = std::make_unique<Level3>(window);
    for (int l = 0; l < 3; ++l) {
        auto& env = envs[l];
        env->setTrainingMode(true);
        env->setVirtualSize(size);
        std::srand(7);
        std::mt19937 rng(7);
        std::uniform_int_distribution<int> act(0, 14);
        std::vector<float> s = env->reset(size);
        const int N = 20000;
        std::vector<double> rates;
        for (int rep = 0; rep < 7; ++rep) {
            int episodes = 1;
            auto t0 = Clock::now();
            for (int i = 0; i < N; ++i) {
                float r; bool d;
                s = env->step(act(rng), r, d);
                if (d) { s = env->reset(size); ++episodes; }
            }
            rates.push_back(N / secs(t0, Clock::now()));
        }
        std::sort(rates.begin(), rates.end());
        std::cout << "OLD env level " << (l + 1) << " steps/s: median " << rates[3] << " best " << rates.back() << " worst " << rates.front() << " (n=7, step only, random actions)\n";
    }

    // Replay sampling: 50k-entry buffer, batch 64.
    ReplayBuffer buf(50000);
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int i = 0; i < 50000; ++i) {
        Experience e; e.state.resize(55); e.next_state.resize(55);
        for (auto& f : e.state) f = u(rng);
        for (auto& f : e.next_state) f = u(rng);
        e.action = i % 15; e.reward = u(rng); e.done = (i % 97 == 0);
        buf.push(std::move(e));
    }
    {
        const int N = 1000;
        std::vector<double> rates; size_t sink = 0;
        for (int rep = 0; rep < 7; ++rep) {
            auto t0 = Clock::now();
            for (int i = 0; i < N; ++i) sink += buf.sample(64).size();
            rates.push_back(N / secs(t0, Clock::now()));
        }
        std::sort(rates.begin(), rates.end());
        std::cout << "OLD replay sample(64)/s from 50k: median " << rates[3] << " best " << rates.back() << " worst " << rates.front() << " (n=7) sink=" << sink << "\n";
    }
    {
        DQNAgent agent;
        const int N = 300;
        for (int i = 0; i < 20; ++i) agent.learn(buf.sample(64));
        std::vector<double> rates;
        for (int rep = 0; rep < 7; ++rep) {
            auto t0 = Clock::now();
            for (int i = 0; i < N; ++i) agent.learn(buf.sample(64));
            rates.push_back(N / secs(t0, Clock::now()));
        }
        std::sort(rates.begin(), rates.end());
        std::cout << "OLD sample+learn(64) updates/s: median " << rates[3] << " best " << rates.back() << " worst " << rates.front() << " (n=7)\n";
    }
    return 0;
}
