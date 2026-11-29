#include "Episode.hpp"

#include <algorithm>
#include <vector>

EpisodeStats runEpisode(const MaskLibrary& masks, const EpisodeConfig& cfg, IPolicy& policy, std::uint64_t epSeed) {
    Simulation sim(masks, gameplayConfig(cfg.level, cfg.maxSteps, cfg.idleTimeout));
    sim.reset(envSeedOf(epSeed));
    policy.reset(policySeedOf(epSeed));
    ActionHolder holder(cfg.holdMin, cfg.holdMax, holdSeedOf(epSeed));

    EpisodeStats st;
    std::vector<float> obs(RLConfig::STATE_DIM);
    int action = kActionIdle;
    for (;;) {
        if (holder.needsDecision()) {
            sim.observe(obs.data());
            action = policy.act(obs.data());
            holder.startHold();
            ++st.decisions;
            ++st.actionCounts[static_cast<std::size_t>(action)];
        }
        const StepResult r = sim.step(action);
        if (cfg.stateTrace)  cfg.stateTrace->push_back(sim.stateHash());
        if (cfg.actionTrace) cfg.actionTrace->push_back(action);
        holder.consumeFrame();
        st.reward += r.reward;
        ++st.frames;
        st.maxThreats = std::max(st.maxThreats, sim.threatCount());
        if (r.done()) {
            st.terminated = r.terminated;
            st.truncated  = r.truncated;
            st.reason     = r.reason;
            break;
        }
    }
    st.treasures = sim.treasuresCollected();
    st.score = sim.score();
    return st;
}
