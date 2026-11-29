// ─── NativeDQN.cpp ────────────────────────────────────────────────────────────
// Implementation of the framework-free DQN inference engine and the version-1
// binary model format. See include/NativeDQN.hpp for the format specification.
// Standard C++17 only — this file must never include torch or SFML headers.
#include "NativeDQN.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

static_assert(sizeof(float) == 4, "NativeDQN requires 32-bit float");
static_assert(std::numeric_limits<float>::is_iec559, "NativeDQN requires IEEE-754 float");
static_assert(NativeDQN::InputDim == 56 && NativeDQN::LegacyInputDim == 55 && NativeDQN::HiddenDim == 128 &&
              NativeDQN::ActionDim == 15,
              "The model format is defined for 56-128-128-15 (schema 3; 55 inputs for schema 1/2). If RLConfig "
              "changes, bump the state schema and re-export the model.");
static_assert(NativeDQN::FileBytes == 103024, "unexpected schema-3 file size");
static_assert(NativeDQN::Schema2FileBytes == 102512, "unexpected schema-2 file size");
static_assert(NativeDQN::LegacyFileBytes == 102508, "unexpected v1 file size");

namespace {

constexpr char          kMagic[8]     = {'H','Y','D','N','D','Q','N','\0'};
constexpr std::size_t   kMaxFileBytes = 16u * 1024u * 1024u;  // sanity cap on reads

// ── Little-endian primitives (independent of host byte order) ────────────────
void putU32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void putU64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}
void putF32(std::vector<std::uint8_t>& out, float f) {
    std::uint32_t bits;
    std::memcpy(&bits, &f, 4);
    putU32(out, bits);
}
std::uint32_t getU32(const std::uint8_t* p) {
    return  static_cast<std::uint32_t>(p[0])        |
           (static_cast<std::uint32_t>(p[1]) << 8)  |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}
std::uint64_t getU64(const std::uint8_t* p) {
    return static_cast<std::uint64_t>(getU32(p)) |
          (static_cast<std::uint64_t>(getU32(p + 4)) << 32);
}
float getF32(const std::uint8_t* p) {
    const std::uint32_t bits = getU32(p);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

std::string describeDims(const std::uint32_t d[4]) {
    std::ostringstream os;
    os << d[0] << "-" << d[1] << "-" << d[2] << "-" << d[3];
    return os.str();
}

void requireSize(const char* name, const std::vector<float>& v, std::size_t expected) {
    if (v.size() != expected) {
        std::ostringstream os;
        os << "NativeDQN: tensor " << name << " has " << v.size()
           << " values, expected " << expected;
        throw std::invalid_argument(os.str());
    }
}

void requireFinite(const char* name, const std::vector<float>& v) {
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i])) {
            std::ostringstream os;
            os << "NativeDQN: non-finite value in tensor " << name << " at index " << i;
            throw NativeModelError(os.str());
        }
    }
}

// out[i] = bias[i] + sum_j weight[i][j] * in[j], accumulated in float32 in index
// order. (-std=c++17 disables FMA contraction in GCC; no -ffast-math allowed.)
void dense(const float* in, std::size_t inDim, const std::vector<float>& weight,
           const std::vector<float>& bias, float* out, std::size_t outDim) {
    for (std::size_t i = 0; i < outDim; ++i) {
        float sum = bias[i];
        const float* row = weight.data() + i * inDim;
        for (std::size_t j = 0; j < inDim; ++j) sum += row[j] * in[j];
        out[i] = sum;
    }
}

void relu(float* v, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) v[i] = v[i] > 0.0f ? v[i] : 0.0f;
}

} // namespace

// ─── CRC-32 ───────────────────────────────────────────────────────────────────
std::uint32_t NativeDQN::crc32(const std::uint8_t* data, std::size_t size) noexcept {
    static const auto table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    std::uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < size; ++i) c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

// ─── Parameters ───────────────────────────────────────────────────────────────
void NativeDQN::Parameters::validate() const {
    if (inputDim != InputDim && inputDim != LegacyInputDim) {
        std::ostringstream os;
        os << "NativeDQN: unsupported input dimension " << inputDim << " (expected " << InputDim
           << ", or " << LegacyInputDim << " for a schema-1/2 model)";
        throw std::invalid_argument(os.str());
    }
    requireSize("fc1.weight", w1, HiddenDim * inputDim);
    requireSize("fc1.bias",   b1, HiddenDim);
    requireSize("fc2.weight", w2, HiddenDim * HiddenDim);
    requireSize("fc2.bias",   b2, HiddenDim);
    requireSize("fc3.weight", w3, ActionDim * HiddenDim);
    requireSize("fc3.bias",   b3, ActionDim);
    requireFinite("fc1.weight", w1); requireFinite("fc1.bias", b1);
    requireFinite("fc2.weight", w2); requireFinite("fc2.bias", b2);
    requireFinite("fc3.weight", w3); requireFinite("fc3.bias", b3);
}

// ─── Serialisation ────────────────────────────────────────────────────────────
namespace {
void requireSchemaMatchesInput(unsigned schema, std::size_t inputDim) {
    const bool current = schema == NativeDQN::StateSchema;
    if ((current && inputDim != NativeDQN::InputDim) || (!current && inputDim != NativeDQN::LegacyInputDim)) {
        std::ostringstream os;
        os << "NativeDQN: state schema " << schema << " cannot have " << inputDim << " input features";
        throw std::invalid_argument(os.str());
    }
}
}  // namespace

std::vector<std::uint8_t> NativeDQN::serialize(const Parameters& p, unsigned schema) {
    p.validate();
    requireSchemaMatchesInput(schema, p.inputDim);
    std::vector<std::uint8_t> payload;
    payload.reserve(NativeDQN::parameterCountFor(p.inputDim) * 4);
    for (const auto* t : {&p.w1, &p.b1, &p.w2, &p.b2, &p.w3, &p.b3})
        for (float f : *t) putF32(payload, f);

    std::vector<std::uint8_t> out;
    out.reserve(HeaderBytes + payload.size());
    out.insert(out.end(), kMagic, kMagic + 8);
    putU32(out, FormatVersion);
    putU32(out, DTypeFloat32);
    putU32(out, NumLayers);
    putU32(out, static_cast<std::uint32_t>(p.inputDim));
    putU32(out, static_cast<std::uint32_t>(HiddenDim));
    putU32(out, static_cast<std::uint32_t>(HiddenDim));
    putU32(out, static_cast<std::uint32_t>(ActionDim));
    putU64(out, payload.size());
    putU32(out, crc32(payload.data(), payload.size()));
    putU32(out, schema);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

void NativeDQN::save_model(const std::string& path, const Parameters& params, unsigned schema) {
    const std::vector<std::uint8_t> bytes = serialize(params, schema);   // validates
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) throw NativeModelError("NativeDQN: cannot create model file: " + tmp);
        f.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
        f.flush();
        if (!f) {
            f.close();
            std::remove(tmp.c_str());
            throw NativeModelError("NativeDQN: failed to write model file: " + tmp);
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        throw NativeModelError("NativeDQN: cannot move model into place: " + path);
    }
}

// ─── Loading ──────────────────────────────────────────────────────────────────
void NativeDQN::load_from_bytes(const std::uint8_t* data, std::size_t size, LoadOptions opt) {
    if (data == nullptr && size != 0)
        throw NativeModelError("NativeDQN: null model buffer");
    if (size < LegacyHeaderBytes) {
        std::ostringstream os;
        os << "NativeDQN: model too small (" << size << " bytes, header needs "
           << LegacyHeaderBytes << ")";
        throw NativeModelError(os.str());
    }
    if (std::memcmp(data, kMagic, sizeof(kMagic)) != 0)
        throw NativeModelError("NativeDQN: invalid model signature (not a Hydronaut native model)");

    const std::uint32_t version = getU32(data + 8);
    if (version != FormatVersion && version != LegacyFormatVersion) {
        std::ostringstream os;
        os << "NativeDQN: unsupported model format version " << version
           << " (this build reads version " << FormatVersion << ")";
        throw NativeModelError(os.str());
    }
    const bool legacyFile = version == LegacyFormatVersion;
    const std::size_t headerBytes = legacyFile ? LegacyHeaderBytes : HeaderBytes;
    if (size < headerBytes) {
        std::ostringstream os;
        os << "NativeDQN: model too small (" << size << " bytes, header needs " << headerBytes << ")";
        throw NativeModelError(os.str());
    }

    const std::uint32_t dtype = getU32(data + 12);
    if (dtype != DTypeFloat32) {
        std::ostringstream os;
        os << "NativeDQN: unsupported tensor dtype code " << dtype << " (expected float32 = 1)";
        throw NativeModelError(os.str());
    }
    const std::uint32_t layers = getU32(data + 16);
    if (layers != NumLayers) {
        std::ostringstream os;
        os << "NativeDQN: model has " << layers << " layers, expected " << NumLayers;
        throw NativeModelError(os.str());
    }

    // State schema first: v1 files predate the field and are schema 1 by definition. A model of
    // another schema is never loaded unless the caller explicitly asked for an older one.
    const unsigned schema = legacyFile ? RLConfig::LEGACY_STATE_SCHEMA : getU32(data + 48);
    if (schema != StateSchema) {
        const bool older = schema == RLConfig::LEGACY_STATE_SCHEMA || schema == RLConfig::PREVIOUS_STATE_SCHEMA;
        if (!(opt.allowLegacySchema && older)) {
            std::ostringstream os;
            os << "NativeDQN: incompatible state schema: the model was trained on observation schema "
               << schema << (legacyFile ? " (legacy v1 file)" : "") << ", this build uses schema "
               << StateSchema << ". The observation layout changed (see ObservationSchema.hpp), so the "
               << "model cannot be used; train a new one with train_hydronaut.";
            throw NativeModelError(os.str());
        }
    }
    const std::size_t inputDim = schema == StateSchema ? InputDim : LegacyInputDim;
    const std::size_t payloadSize = parameterCountFor(inputDim) * 4;
    const std::size_t fileBytes = headerBytes + payloadSize;

    std::uint32_t dims[4];
    for (int i = 0; i < 4; ++i) dims[i] = getU32(data + 20 + 4 * i);
    const std::uint32_t want[4] = {
        static_cast<std::uint32_t>(inputDim),  static_cast<std::uint32_t>(HiddenDim),
        static_cast<std::uint32_t>(HiddenDim), static_cast<std::uint32_t>(ActionDim)};
    if (!std::equal(dims, dims + 4, want)) {
        throw NativeModelError("NativeDQN: model architecture mismatch: file is " +
                               describeDims(dims) + ", this build expects " + describeDims(want));
    }
    const std::uint64_t payloadBytes = getU64(data + 36);
    if (payloadBytes != payloadSize) {
        std::ostringstream os;
        os << "NativeDQN: header payload size " << payloadBytes << " != expected " << payloadSize;
        throw NativeModelError(os.str());
    }
    if (size < fileBytes) {
        std::ostringstream os;
        os << "NativeDQN: truncated model (" << size << " bytes, expected " << fileBytes << ")";
        throw NativeModelError(os.str());
    }
    if (size > fileBytes) {
        std::ostringstream os;
        os << "NativeDQN: unexpected trailing bytes (" << (size - fileBytes) << ")";
        throw NativeModelError(os.str());
    }
    const std::uint8_t* payload = data + headerBytes;
    const std::uint32_t storedCrc = getU32(data + 44);
    const std::uint32_t actualCrc = crc32(payload, payloadSize);
    if (storedCrc != actualCrc) {
        std::ostringstream os;
        os << "NativeDQN: checksum mismatch (stored 0x" << std::hex << storedCrc
           << ", computed 0x" << actualCrc << ") — model file is corrupt";
        throw NativeModelError(os.str());
    }

    // Decode into temporaries; adopt only after full validation.
    Parameters p;
    p.inputDim = inputDim;
    std::size_t off = 0;
    auto take = [&](std::vector<float>& t, std::size_t n) {
        t.resize(n);
        for (std::size_t i = 0; i < n; ++i, off += 4) t[i] = getF32(payload + off);
    };
    take(p.w1, HiddenDim * inputDim);   take(p.b1, HiddenDim);
    take(p.w2, HiddenDim * HiddenDim);  take(p.b2, HiddenDim);
    take(p.w3, ActionDim * HiddenDim);  take(p.b3, ActionDim);
    p.validate();                       // rejects NaN / Inf weights

    m_p = std::move(p);
    m_schema = schema;
    m_loaded = true;
}

void NativeDQN::load_from_stream(std::istream& in, LoadOptions opt) {
    std::vector<std::uint8_t> bytes;
    char buf[4096];
    while (in.read(buf, sizeof(buf)) || in.gcount() > 0) {
        bytes.insert(bytes.end(), reinterpret_cast<std::uint8_t*>(buf),
                     reinterpret_cast<std::uint8_t*>(buf) + in.gcount());
        if (bytes.size() > kMaxFileBytes)
            throw NativeModelError("NativeDQN: model stream too large");
    }
    load_from_bytes(bytes.data(), bytes.size(), opt);
}

void NativeDQN::load_model(const std::string& path, LoadOptions opt) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw NativeModelError("NativeDQN: cannot open model file: " + path);
    // A directory can be "opened" on Linux but reads fail; surface that clearly.
    file.seekg(0, std::ios::end);
    const std::streamoff len = file.tellg();
    if (!file || len < 0)
        throw NativeModelError("NativeDQN: cannot read model file (is it a directory?): " + path);
    if (static_cast<std::uint64_t>(len) > kMaxFileBytes)
        throw NativeModelError("NativeDQN: model file too large: " + path);
    file.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(len));
    if (len > 0) file.read(reinterpret_cast<char*>(bytes.data()), len);
    if (!file) throw NativeModelError("NativeDQN: error reading model file: " + path);
    try {
        load_from_bytes(bytes.data(), bytes.size(), opt);
    } catch (const NativeModelError& e) {
        throw NativeModelError(std::string(e.what()) + " [" + path + "]");
    }
}

int NativeDQN::peek_state_schema(const std::string& path) noexcept {
    try {
        std::ifstream f(path, std::ios::binary);
        if (!f) return -1;
        std::uint8_t h[HeaderBytes] = {};
        f.read(reinterpret_cast<char*>(h), sizeof h);
        const std::size_t got = static_cast<std::size_t>(f.gcount());
        if (got < LegacyHeaderBytes || std::memcmp(h, kMagic, sizeof(kMagic)) != 0) return -1;
        const std::uint32_t version = getU32(h + 8);
        if (version == LegacyFormatVersion) return static_cast<int>(RLConfig::LEGACY_STATE_SCHEMA);
        if (version == FormatVersion && got >= HeaderBytes) return static_cast<int>(getU32(h + 48));
        return -1;
    } catch (...) {
        return -1;
    }
}

void NativeDQN::set_parameters(Parameters params, unsigned schema) {
    params.validate();
    requireSchemaMatchesInput(schema, params.inputDim);
    m_p = std::move(params);
    m_schema = schema;
    m_loaded = true;
}

NativeDQN::Parameters NativeDQN::parameters() const {
    if (!m_loaded) throw std::runtime_error("NativeDQN: model not loaded");
    return m_p;
}

// ─── Inference ────────────────────────────────────────────────────────────────
NativeDQN::QValues NativeDQN::q_values(const float* state, std::size_t count) const {
    if (!m_loaded) throw std::runtime_error("NativeDQN: model not loaded");
    const std::size_t inputDim = m_p.inputDim;
    if (state == nullptr || count != inputDim) {
        std::ostringstream os;
        os << "NativeDQN: expected " << inputDim << " state features, got " << count;
        throw std::invalid_argument(os.str());
    }
    for (std::size_t i = 0; i < inputDim; ++i) {
        if (!std::isfinite(state[i])) {
            std::ostringstream os;
            os << "NativeDQN: non-finite state feature at index " << i;
            throw std::invalid_argument(os.str());
        }
    }
    std::array<float, HiddenDim> h1;
    std::array<float, HiddenDim> h2;
    QValues q;
    dense(state, inputDim,  m_p.w1, m_p.b1, h1.data(), HiddenDim);
    relu(h1.data(), HiddenDim);
    dense(h1.data(), HiddenDim, m_p.w2, m_p.b2, h2.data(), HiddenDim);
    relu(h2.data(), HiddenDim);
    dense(h2.data(), HiddenDim, m_p.w3, m_p.b3, q.data(), ActionDim);
    for (float v : q)
        if (!std::isfinite(v))
            throw std::runtime_error("NativeDQN: non-finite Q-value (numeric overflow)");
    return q;
}

int NativeDQN::argmax(const QValues& q) noexcept {
    int best = 0;
    for (std::size_t i = 1; i < q.size(); ++i)
        if (q[i] > q[static_cast<std::size_t>(best)]) best = static_cast<int>(i);
    return best;
}
