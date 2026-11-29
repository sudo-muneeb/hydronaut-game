#include "HumanTrainer.hpp"
#include "DQNAgent.hpp"
#include "NativeDQN.hpp"
#include "ReplayBuffer.hpp"
#include <filesystem>
#include <iostream>

static const int SAVE_EVERY_FRAMES = 1000;

struct HumanTrainer::Impl {
    DQNAgent     agent;
    ReplayBuffer buffer{RLConfig::BUFFER_CAPACITY};
    Batch        batch;
};

bool HumanTrainer::isAvailable() noexcept { return true; }

HumanTrainer& HumanTrainer::instance() {
    static HumanTrainer instance;
    return instance;
}

HumanTrainer::HumanTrainer() = default;
HumanTrainer::~HumanTrainer() {
    // Intentionally empty: LibTorch may be tearing down. Call shutdown() at the end of main().
}

void HumanTrainer::shutdown() {
    if (m_initialized) {
        saveModel();
        m_impl.reset();   // release torch modules before global destruction
        m_initialized = false;
    }
}

void HumanTrainer::initIfNeeded() {
    if (m_initialized) return;
    m_impl = std::make_unique<Impl>();

    const std::string path = RLConfig::MODEL_PATH;
    if (std::filesystem::exists(path)) {
        const int schema = DQNAgent::checkpoint_schema(path);
        if (schema == static_cast<int>(RLConfig::STATE_SCHEMA_VERSION)) {
            try {
                m_impl->agent.load_model(path);
                std::cout << "[HumanTrainer] Continuing from " << path << "\n";
            } catch (const std::exception& e) {
                std::cerr << "[HumanTrainer] Could not load " << path << " (" << e.what() << "); starting fresh.\n";
            }
        } else {
            std::cerr << "[HumanTrainer] " << path << " has state schema " << schema
                      << " (need " << RLConfig::STATE_SCHEMA_VERSION << "); it will be left untouched and "
                      << "saving is disabled for this session.\n";
            m_impl.reset();
            return;   // m_initialized stays false: nothing is recorded or saved
        }
    } else {
        std::cout << "[HumanTrainer] No model found. Training from scratch into " << path << ".\n";
    }
    m_impl->agent.ensureTrainMode();
    m_impl->agent.setEpsilon(0.01f);   // unused for learning from a human; kept small
    m_initialized = true;
}

void HumanTrainer::recordTransition(const std::vector<float>& state, int action, float discountedReturn,
                                    int frames, bool terminated, const std::vector<float>& next) {
    if (action < 0 || action >= RLConfig::ACTION_DIM || frames < 1) return;
    if (state.size() != static_cast<std::size_t>(RLConfig::STATE_DIM) || next.size() != state.size()) return;
    initIfNeeded();
    if (!m_initialized) return;

    m_impl->buffer.push(state.data(), action, discountedReturn, frames, terminated, next.data());
    m_frames += frames;

    if (m_impl->buffer.canSample(RLConfig::WARMUP_EXP) && m_frames - m_lastLearn >= RLConfig::LEARN_EVERY) {
        m_lastLearn = m_frames;
        m_impl->buffer.sample(RLConfig::BATCH_SIZE, m_impl->batch);
        m_impl->agent.learn(m_impl->batch);
    }
    if (terminated || m_frames % SAVE_EVERY_FRAMES < frames) saveModel();
}

void HumanTrainer::saveModel() {
    if (!m_initialized || !m_impl) return;
    try {
        m_impl->agent.save_model(RLConfig::MODEL_PATH);
        m_impl->agent.export_native_model(RLConfig::NATIVE_MODEL_PATH);
        std::cout << "[HumanTrainer] Saved model (" << m_frames << " frames trained).\n";
    } catch (const std::exception& e) {
        std::cerr << "[HumanTrainer] Save failed: " << e.what() << "\n";
    }
}
