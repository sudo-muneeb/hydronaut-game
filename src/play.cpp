// ─── play.cpp ────────────────────────────────────────────────────────────────
// Visual AI playback. Loads the exported native model (NO LibTorch at build or run
// time) and drives the same Simulation the human game and training use; GameView
// only draws it.
//
// Action holding matches training and evaluation by default (4-8 frames, drawn from
// the same ActionHolder). A slower, more human cadence is available explicitly,
// e.g. `--hold 15 60` (the original playback setting).
//
// Usage:  play_hydronaut [level 1|2|3] [seed] [options]
//   --model PATH      native model file (default: hydronaut_dqn_v2.bin)
//   --policy NAME     dqn (default) | heuristic | random
//   --hold MIN MAX    action hold range in frames (default: 4 8)
//   --episodes N      exit after N episodes (default: until the window is closed)
//   --max-frames N    end an episode after N frames, as a time-limit truncation
//   --idle-timeout    apply the experimental idle-timeout rule (off, like the real game, by default)
#include <SFML/Audio.hpp>
#include <SFML/Graphics.hpp>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "AssetManager.hpp"
#include "Constants.hpp"
#include "Episode.hpp"
#include "GameView.hpp"
#include "Policies.hpp"
#include "RLConfig.hpp"
#include "Simulation.hpp"

namespace {
struct PlayOptions {
    int           level     = 2;
    std::uint64_t seed      = RLConfig::RANDOM_SEED;
    std::string   modelPath = RLConfig::NATIVE_MODEL_PATH;
    std::string   policy    = "dqn";
    int           holdMin   = RLConfig::HOLD_MIN;
    int           holdMax   = RLConfig::HOLD_MAX;
    int           episodes  = 0;    // 0 = unlimited
    int           maxFrames = 0;    // 0 = unlimited
    bool          idleTimeout = false;
};

bool parseArgs(int argc, char* argv[], PlayOptions& o) {
    int positional = 0;
    auto need = [&](int i, int n) {
        if (i + n >= argc) { std::cerr << "Option " << argv[i] << " needs " << n << " value(s)\n"; return false; }
        return true;
    };
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--model")            { if (!need(i, 1)) return false; o.modelPath = argv[++i]; }
            else if (a == "--policy")      { if (!need(i, 1)) return false; o.policy = argv[++i]; }
            else if (a == "--hold")        { if (!need(i, 2)) return false; o.holdMin = std::stoi(argv[++i]); o.holdMax = std::stoi(argv[++i]); }
            else if (a == "--episodes")    { if (!need(i, 1)) return false; o.episodes = std::stoi(argv[++i]); }
            else if (a == "--max-frames")  { if (!need(i, 1)) return false; o.maxFrames = std::stoi(argv[++i]); }
            else if (a == "--idle-timeout") o.idleTimeout = true;
            else if (!a.empty() && a[0] == '-') { std::cerr << "Unknown option: " << a << "\n"; return false; }
            else if (positional == 0) { ++positional; o.level = std::stoi(a); }
            else if (positional == 1) { ++positional; o.seed = std::stoull(a); }
            else { std::cerr << "Unexpected argument: " << a << "\n"; return false; }
        }
    } catch (const std::exception&) {
        std::cerr << "Invalid numeric argument\n";
        return false;
    }
    if (o.holdMin < 1 || o.holdMax < o.holdMin) { std::cerr << "--hold needs 1 <= MIN <= MAX\n"; return false; }
    if (o.episodes < 0 || o.maxFrames < 0)       { std::cerr << "--episodes/--max-frames must be >= 0\n"; return false; }
    if (o.policy != "dqn" && o.policy != "heuristic" && o.policy != "random") {
        std::cerr << "--policy must be dqn, heuristic or random\n";
        return false;
    }
    return true;
}
}  // namespace

int main(int argc, char* argv[]) {
    PlayOptions opt;
    if (!parseArgs(argc, argv, opt) || opt.level < 1 || opt.level > 3) {
        std::cerr << "Usage: play_hydronaut [1|2|3] [seed] [--model PATH] [--policy dqn|heuristic|random]"
                     " [--hold MIN MAX] [--episodes N] [--max-frames N] [--idle-timeout]\n";
        return EXIT_FAILURE;
    }

    // Load the model FIRST so a missing, corrupt or incompatible model fails fast, before
    // any window or audio device is opened.
    NativeDQN model;
    std::unique_ptr<IPolicy> policy;
    if (opt.policy == "dqn") {
        try {
            model.load_model(opt.modelPath);
        } catch (const std::exception& e) {
            std::cerr << "[FATAL] " << e.what() << "\n"
                      << "        Train one with train_hydronaut, or export a trained checkpoint with scripts/export-model.sh\n";
            return EXIT_FAILURE;
        }
        std::cout << "[play] Native model loaded: " << opt.modelPath << " (state schema " << model.state_schema() << ")\n";
        policy = std::make_unique<NativePolicy>(model);
    } else if (opt.policy == "heuristic") {
        policy = std::make_unique<HeuristicPolicy>();
    } else {
        policy = std::make_unique<RandomPolicy>();
    }

    try {
        sf::RenderWindow window(sf::VideoMode(1920u, 1080u),
                                "Hydronaut - AI Play (level " + std::to_string(opt.level) + ")", sf::Style::Default);
        window.setFramerateLimit(60);
        AssetManager::instance().loadAll();

        sf::Music music;
        if (music.openFromFile(ASSET_MUSIC)) { music.setLoop(true); music.setVolume(10.f); music.play(); }

        Simulation sim(AssetManager::instance().masks(),
                       gameplayConfig(static_cast<LevelId>(opt.level), opt.maxFrames, opt.idleTimeout));
        GameView view(window);

        std::cout << "[play] level " << opt.level << " | policy " << policy->name() << " | seed " << opt.seed
                  << " | action hold " << opt.holdMin << "-" << opt.holdMax << " frames | state dim "
                  << RLConfig::STATE_DIM << "\n       ESC or close the window to quit.\n\n";

        std::vector<float> obs(RLConfig::STATE_DIM);
        int episode = 0;
        while (window.isOpen() && !(opt.episodes > 0 && episode >= opt.episodes)) {
            const std::uint64_t epSeed = episodeSeed(opt.seed, opt.level, episode);
            ++episode;
            sim.reset(envSeedOf(epSeed));
            policy->reset(policySeedOf(epSeed));
            ActionHolder holder(opt.holdMin, opt.holdMax, holdSeedOf(epSeed));
            view.clearEffects();

            double totalReward = 0.0;
            int decisions = 0, action = kActionIdle;
            bool finished = false, truncated = false;
            while (window.isOpen() && !finished) {
                sf::Event ev;
                while (window.pollEvent(ev)) {
                    if (ev.type == sf::Event::Closed || (ev.type == sf::Event::KeyPressed && ev.key.code == sf::Keyboard::Escape))
                        window.close();
                    if (ev.type == sf::Event::Resized) view.resize(ev.size.width, ev.size.height);
                }
                if (!window.isOpen()) break;

                if (holder.needsDecision()) {
                    sim.observe(obs.data());
                    action = policy->act(obs.data());
                    if (!isValidAction(action)) throw std::runtime_error("policy produced an invalid action");
                    holder.startHold();
                    ++decisions;
                }
                const StepResult r = sim.step(action);
                holder.consumeFrame();
                totalReward += r.reward;
                view.onTick(sim, r);
                view.render(sim, GameView::actionLabel(action));
                finished = r.done();
                truncated = r.truncated;
            }
            if (finished) {
                std::cout << "Episode " << episode << " | Frames: " << sim.tick() << " | Decisions: " << decisions
                          << " | Reward: " << totalReward << " | Treasures: " << sim.treasuresCollected()
                          << (truncated ? " (time limit)" : "") << "\n";
                if (opt.episodes == 0 || episode < opt.episodes) sf::sleep(sf::milliseconds(600));
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[FATAL] " << e.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
