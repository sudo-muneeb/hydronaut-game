#pragma once
// ─── NativeDQN.hpp ────────────────────────────────────────────────────────────
// Framework-free CPU inference for Hydronaut's DQN:
//
//     56 ──Linear──▶ 128 ──ReLU──Linear──▶ 128 ──ReLU──Linear──▶ 15 (raw Q)
//
// (56 = observation schema 3. Schema 1 and 2 networks have 55 inputs; they can be loaded
// READ-ONLY with NativeLoadOptions::allowLegacySchema for inspection and baseline evaluation,
// and are fed the first 55 entries of an observation, which is exactly schema 2.)
//
// Standard C++17 only. No LibTorch, PyTorch, ONNX Runtime or other ML runtime.
// The layer sizes come from RLConfig.hpp, the same constants the LibTorch
// training network (DQNAgent.hpp) is built from, so the architecture is defined
// once. RLConfig.hpp itself only includes <string>.
//
// ── Binary model format, version 2 ("HYDNDQN") ───────────────────────────────
// All integers and floats are LITTLE-ENDIAN regardless of host byte order.
//
//   offset  size  field
//   ------  ----  ---------------------------------------------------------
//        0     8  magic           ASCII "HYDNDQN" followed by one 0x00 byte
//        8     4  format_version  uint32, currently 2
//       12     4  dtype           uint32, 1 = IEEE-754 binary32 (float32)
//       16     4  num_layers      uint32, 3 (Linear layers)
//       20    16  dims[4]         uint32 x4 = {input, hidden1, hidden2, output}
//                                 = {56, 128, 128, 15} (schema 3); {55, ...} for schema 1/2
//       36     8  payload_bytes   uint64, size of the tensor payload in bytes
//       44     4  payload_crc32   uint32, CRC-32 (IEEE 802.3, as in zlib) of
//                                 the payload bytes
//       48     4  state_schema    uint32, observation layout the network was
//                                 trained on (ObservationSchema.hpp). This build
//                                 requires RLConfig::STATE_SCHEMA_VERSION (3).
//       52     -  payload         float32 tensors, packed with no padding:
//                                   fc1.weight [128][56]   (out-major, row-major
//                                   fc1.bias   [128]        = PyTorch nn.Linear
//                                   fc2.weight [128][128]     weight layout:
//                                   fc2.bias   [128]          weight[out][in])
//                                   fc3.weight [15][128]
//                                   fc3.bias   [15]
//
//   Format version 2 file size is exactly 52 + 4 * (128*I + 128 + 128*128 + 128 + 15*128 + 15)
//   bytes for I input features: 103,024 for schema 3 (I = 56), 102,512 for a schema-2 model (I = 55).
//
// Version 1 (legacy) is the same without the state_schema field: a 48-byte header
// and 102,508 bytes in total. A v1 file is by definition state schema 1. Schema 1 and 2
// models are READ ONLY, and only when NativeLoadOptions::allowLegacySchema is set (parity
// tests, inspection, baseline evaluation); the game and play_hydronaut reject them, so a
// network trained on another observation layout can never be loaded as schema 3 by accident.
//
// A loader MUST reject: wrong magic, unknown version, unknown dtype, a layer
// count or dimensions different from what it was built for, a state schema other
// than the build's (unless legacy loading was requested for schema 1), a file size
// that does not match the header (truncation or trailing bytes), a CRC mismatch,
// and any non-finite (NaN/Inf) weight. NativeDQN implements all of these.
//
// Numerics: float32 multiply-accumulate in index order, no FMA contraction, no
// reassociation (do not build this file with -ffast-math). Results are
// therefore bit-for-bit repeatable for a given model and input.
//
// Thread safety: after load, q_values()/choose_action() are const and may be
// called concurrently. load_model()/set_parameters() must not race with them.
#include <array>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <stdexcept>
#include <string>
#include <vector>
#include "RLConfig.hpp"

// Thrown when a model file/buffer cannot be read, is malformed, is
// incompatible, or contains invalid values. Never thrown for a valid model.
class NativeModelError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Accept a model of an OLDER schema (1 or 2; 55 inputs). Only for tools that must read the
// original checkpoints or evaluate the old baseline; never for playing.
struct NativeLoadOptions {
    bool allowLegacySchema = false;
};

namespace NativeDQNDetail {
// Number of float32 parameters of the 3-layer network for `inputDim` input features.
constexpr std::size_t parameterCount(std::size_t inputDim) {
    const std::size_t H = static_cast<std::size_t>(RLConfig::HIDDEN_DIM), A = static_cast<std::size_t>(RLConfig::ACTION_DIM);
    return (H * inputDim + H) + (H * H + H) + (A * H + A);
}
}  // namespace NativeDQNDetail

class NativeDQN {
public:
    // ── Architecture (single source of truth: RLConfig.hpp) ───────────────────
    static constexpr std::size_t InputDim  = static_cast<std::size_t>(RLConfig::STATE_DIM);          // current schema (56)
    static constexpr std::size_t LegacyInputDim = static_cast<std::size_t>(RLConfig::STATE_DIM_SCHEMA2);   // schema 1/2 (55)
    static constexpr std::size_t HiddenDim = static_cast<std::size_t>(RLConfig::HIDDEN_DIM);
    static constexpr std::size_t ActionDim = static_cast<std::size_t>(RLConfig::ACTION_DIM);

    // ── Format constants ──────────────────────────────────────────────────────
    static constexpr std::uint32_t FormatVersion = 2;
    static constexpr std::uint32_t LegacyFormatVersion = 1;   // read-only, schema 1
    static constexpr std::uint32_t DTypeFloat32  = 1;
    static constexpr std::uint32_t NumLayers     = 3;
    static constexpr std::size_t   HeaderBytes   = 52;
    static constexpr std::size_t   LegacyHeaderBytes = 48;
    static constexpr std::size_t parameterCountFor(std::size_t inputDim) { return NativeDQNDetail::parameterCount(inputDim); }
    static constexpr std::size_t   ParameterCount = NativeDQNDetail::parameterCount(InputDim);              // 25,743
    static constexpr std::size_t   LegacyParameterCount = NativeDQNDetail::parameterCount(LegacyInputDim);  // 25,615
    static constexpr std::size_t   PayloadBytes = ParameterCount * 4;
    static constexpr std::size_t   LegacyPayloadBytes = LegacyParameterCount * 4;
    static constexpr std::size_t   FileBytes    = HeaderBytes + PayloadBytes;                 // 103,024 (schema 3)
    static constexpr std::size_t   Schema2FileBytes = HeaderBytes + LegacyPayloadBytes;       // 102,512 (schema 2)
    static constexpr std::size_t   LegacyFileBytes = LegacyHeaderBytes + LegacyPayloadBytes;  // 102,508 (v1 file, schema 1)
    static constexpr unsigned      StateSchema  = RLConfig::STATE_SCHEMA_VERSION;

    using QValues = std::array<float, ActionDim>;

    // Trained parameters in PyTorch nn.Linear layout: w[out * in_dim + in].
    struct Parameters {
        std::size_t inputDim = InputDim;    // InputDim (schema 3) or LegacyInputDim (schema 1/2)
        std::vector<float> w1, b1, w2, b2, w3, b3;
        // Throws std::invalid_argument on a wrong tensor size and
        // NativeModelError on a non-finite value.
        void validate() const;
    };

    NativeDQN() = default;

    using LoadOptions = NativeLoadOptions;

    // ── Loading ───────────────────────────────────────────────────────────────
    // All loaders are strongly exception-safe: on failure the previously loaded
    // model (if any) is left untouched.
    void load_model(const std::string& path, LoadOptions opt = {});
    void load_from_bytes(const std::uint8_t* data, std::size_t size, LoadOptions opt = {});
    void load_from_stream(std::istream& in, LoadOptions opt = {});
    void set_parameters(Parameters params, unsigned schema = StateSchema);   // validates, then adopts

    bool     is_loaded() const noexcept { return m_loaded; }
    unsigned state_schema() const noexcept { return m_schema; }
    // Number of input features of the loaded network (InputDim, or LegacyInputDim for schema 1/2).
    std::size_t input_dim() const noexcept { return m_p.inputDim; }

    // ── Serialisation (the only writer of the format; the exporter uses it) ───
    static std::vector<std::uint8_t> serialize(const Parameters& params, unsigned schema = StateSchema);
    // Validates, writes to "<path>.tmp", then renames over <path>.
    static void save_model(const std::string& path, const Parameters& params, unsigned schema = StateSchema);
    // Copy of the loaded parameters (for re-export / round-trip tests).
    Parameters parameters() const;

    // ── Inference ─────────────────────────────────────────────────────────────
    // Throws std::runtime_error if no model is loaded, std::invalid_argument if
    // the state does not have exactly input_dim() finite values, and
    // std::runtime_error if the result is not finite.
    QValues q_values(const float* state, std::size_t count) const;
    QValues q_values(const std::vector<float>& state) const {
        return q_values(state.data(), state.size());
    }

    // Greedy action in [0, 14]. Ties resolve to the lowest index (the same
    // convention as std::max_element and torch::argmax on CPU).
    int choose_action(const std::vector<float>& state) const {
        return argmax(q_values(state));
    }
    static int argmax(const QValues& q) noexcept;

    // Reads only the header of `path`. Returns its state schema (1 for a v1 file), or -1 if the
    // file is missing, too short or not a Hydronaut native model. Never throws.
    static int peek_state_schema(const std::string& path) noexcept;

    // CRC-32 (IEEE 802.3 / zlib polynomial) — exposed for tests and tools.
    static std::uint32_t crc32(const std::uint8_t* data, std::size_t size) noexcept;

private:
    Parameters m_p;
    bool       m_loaded = false;
    unsigned   m_schema = StateSchema;
};
