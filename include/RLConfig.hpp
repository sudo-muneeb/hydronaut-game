#pragma once
// ─── RLConfig.hpp ─────────────────────────────────────────────────────────────
// Single source of truth for network shape, observation schema, DQN
// hyperparameters and default file names. Standard C++ only (it is included by
// the framework-free NativeDQN).
#include <string>

namespace RLConfig {

// ─── Network architecture ─────────────────────────────────────────────────────
inline constexpr int   STATE_DIM    = 56;   // see ObservationSchema.hpp (schema 3)
inline constexpr int   STATE_DIM_SCHEMA2 = 55;   // schema 2 = the first 55 entries of schema 3, unchanged
inline constexpr int   HIDDEN_DIM   = 128;
inline constexpr int   ACTION_DIM   = 15;   // 5 directions x {none, dash, sonar}

// Observation schema version. Models record the schema they were trained on and
// every loader/exporter rejects a different one. Version 1 is the original,
// per-level-inconsistent layout; version 2 is the standardized 55-feature layout;
// version 3 appends the level-1 difficulty-progress feature (index 55) and is the
// current one. Schema 1 and 2 models are read-only, for inspection and baseline
// evaluation only (see NativeLoadOptions::allowLegacySchema).
inline constexpr unsigned STATE_SCHEMA_VERSION  = 3;
inline constexpr unsigned PREVIOUS_STATE_SCHEMA = 2;
inline constexpr unsigned LEGACY_STATE_SCHEMA   = 1;

// ─── DQN hyperparameters ──────────────────────────────────────────────────────
// GAMMA is a PER-FRAME discount: an action held for k frames is one semi-Markov
// transition  R = sum_{i<k} GAMMA^i r_i,  Y = R + GAMMA^k * max_a Q_target(s').
inline constexpr float GAMMA        = 0.99f;
inline constexpr float LR           = 1e-3f;    // Adam
inline constexpr float TAU          = 0.005f;   // soft target update
inline constexpr float EPS_START    = 1.0f;
inline constexpr float EPS_END      = 0.08f;
inline constexpr float EPS_DECAY    = 0.995f;   // per episode (legacy schedule, global across levels)
// Per-level exploration (train_hydronaut --eps-schedule decisions): epsilon falls linearly from
// EPS_START to the minimum over this many decisions OF THAT LEVEL. Chosen from the baseline
// mixed runs (results/README.md): about half of each level's decisions in a 2,000-episode run
// (level 1 ~ 51 k, level 2 ~ 177 k, level 3 ~ 60 k decisions).
inline constexpr int   EPS_HORIZON_L1 = 25'000;
inline constexpr int   EPS_HORIZON_L2 = 90'000;
inline constexpr int   EPS_HORIZON_L3 = 30'000;
inline constexpr int   BATCH_SIZE   = 64;
inline constexpr float GRAD_CLIP    = 10.0f;    // global gradient-norm clip

// ─── Episode and loop controls ────────────────────────────────────────────────
inline constexpr int   EPISODES      = 2000;
inline constexpr int   MAX_STEPS     = 8000;    // frames; reaching it is TRUNCATION, not termination
inline constexpr int   LEARN_EVERY   = 4;       // env frames per gradient update
inline constexpr int   WARMUP_EXP    = 64;      // transitions before learning starts
inline constexpr int   HOLD_MIN      = 4;       // action hold, frames (training AND playback default)
inline constexpr int   HOLD_MAX      = 8;
inline constexpr int   PRINT_EVERY   = 10;
inline constexpr int   BUFFER_CAPACITY = 50'000;   // shared buffer (uniform replay) / capacity PER LEVEL (level-balanced)
inline constexpr int   LEVEL_COUNT     = 3;

inline constexpr unsigned RANDOM_SEED = 42;

// ─── Curriculum (fractions of the total episode count) ───────────────────────
inline constexpr float PHASE1_FRACTION = 0.3f;  // levels: [0,0.3) L1, [0.3,0.6) L2, rest L3
inline constexpr float PHASE2_FRACTION = 0.6f;

// ─── Level-1 danger shaping (potential-based; see Simulation::dangerLevel) ───────
inline constexpr float SHAPING_GAMMA = GAMMA;   // F(s,s') = gamma * Phi(s') - Phi(s) with the PER-FRAME gamma
// ─── Seeds that must never overlap (training uses --seed; these are fixed streams) ─
inline constexpr unsigned long long VALIDATION_SEED = 5'000'001ULL;   // checkpoint selection
inline constexpr unsigned long long TEST_SEED       = 9'000'001ULL;   // final held-out reporting only
// ─── Default files ────────────────────────────────────────────────────────────
// hydronaut_dqn.pt/.bin (schema 1) and hydronaut_dqn_v2.pt/.bin (schema 2) are kept
// untouched on disk; these names are for schema-3 models. Training, the exporter and the
// human trainer refuse to write to any of the protected names (isProtectedModelName).
inline const char* MODEL_PATH        = "hydronaut_dqn_v3.pt";
inline const char* NATIVE_MODEL_PATH = "hydronaut_dqn_v3.bin";

// Files that must never be overwritten by training, export or human play: the original
// (schema 1) checkpoint and the schema-2 model. Compared on the file name only.
inline bool isProtectedModelName(const std::string& path) {
    const auto slash = path.find_last_of("/\\");
    const std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
    return base == "hydronaut_dqn.pt" || base == "hydronaut_dqn.bin" ||
           base == "hydronaut_dqn_v2.pt" || base == "hydronaut_dqn_v2.bin";
}
} // namespace RLConfig
