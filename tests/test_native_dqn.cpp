// ─── test_native_dqn ──────────────────────────────────────────────────────────
// Unit tests for the framework-free inference engine and its binary format.
// Links ONLY hydronaut_native (no LibTorch, no SFML). Numerical comparison with
// LibTorch lives in test_native_parity.cpp.
#include "NativeDQN.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks   = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "\n"; \
        }                                                                        \
    } while (0)

template <class Ex>
bool throwsAs(const std::function<void()>& fn, std::string* msg = nullptr) {
    try { fn(); } catch (const Ex& e) { if (msg) *msg = e.what(); return true; }
    catch (...) { return false; }
    return false;
}

constexpr std::size_t I = NativeDQN::InputDim;
constexpr std::size_t H = NativeDQN::HiddenDim;
constexpr std::size_t O = NativeDQN::ActionDim;

// A schema-1/2 style network: 55 inputs.
NativeDQN::Parameters legacyParams(unsigned seed, float scale);

NativeDQN::Parameters zeroParams(std::size_t inputDim = I) {
    NativeDQN::Parameters p;
    p.inputDim = inputDim;
    p.w1.assign(H * inputDim, 0.f); p.b1.assign(H, 0.f);
    p.w2.assign(H * H, 0.f); p.b2.assign(H, 0.f);
    p.w3.assign(O * H, 0.f); p.b3.assign(O, 0.f);
    return p;
}

NativeDQN::Parameters randomParams(unsigned seed, float scale, std::size_t inputDim = I) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(0.f, scale);
    NativeDQN::Parameters p = zeroParams(inputDim);
    for (auto* t : {&p.w1, &p.b1, &p.w2, &p.b2, &p.w3, &p.b3})
        for (float& v : *t) v = n(rng);
    return p;
}

NativeDQN::Parameters legacyParams(unsigned seed, float scale) { return randomParams(seed, scale, NativeDQN::LegacyInputDim); }

std::vector<float> randomState(std::mt19937& rng, std::size_t dim = I) {
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> s(dim);
    for (float& v : s) v = u(rng);
    return s;
}

// Independent reference: straightforward double-precision forward pass.
std::vector<double> referenceQ(const NativeDQN::Parameters& p, const std::vector<float>& x) {
    auto layer = [](const std::vector<float>& w, const std::vector<float>& b,
                    const std::vector<double>& in, std::size_t outDim, bool relu) {
        std::vector<double> out(outDim);
        for (std::size_t o = 0; o < outDim; ++o) {
            double s = b[o];
            for (std::size_t i = 0; i < in.size(); ++i) s += double(w[o * in.size() + i]) * in[i];
            out[o] = (relu && s < 0.0) ? 0.0 : s;
        }
        return out;
    };
    std::vector<double> in(x.begin(), x.end());
    return layer(p.w3, p.b3, layer(p.w2, p.b2, layer(p.w1, p.b1, in, H, true), H, true), O, false);
}

std::string tempPath(const std::string& name) {
    return (std::filesystem::temp_directory_path() /
            ("hydronaut_native_test_" + std::to_string(std::rand()) + "_" + name)).string();
}

void putU32(std::vector<std::uint8_t>& b, std::size_t off, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) b[off + i] = static_cast<std::uint8_t>(v >> (8 * i));
}
void putU64(std::vector<std::uint8_t>& b, std::size_t off, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) b[off + i] = static_cast<std::uint8_t>(v >> (8 * i));
}
void fixCrc(std::vector<std::uint8_t>& b) {
    putU32(b, 44, NativeDQN::crc32(b.data() + NativeDQN::HeaderBytes, NativeDQN::PayloadBytes));
}

bool loadFails(const std::vector<std::uint8_t>& bytes, std::string* msg = nullptr) {
    NativeDQN m;
    return throwsAs<NativeModelError>([&] { m.load_from_bytes(bytes.data(), bytes.size()); }, msg);
}

bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

// ─── Tests ────────────────────────────────────────────────────────────────────

void testConstants() {
    CHECK(I == 56 && NativeDQN::LegacyInputDim == 55 && H == 128 && O == 15);
    CHECK(NativeDQN::ParameterCount == 25743 && NativeDQN::LegacyParameterCount == 25615);
    CHECK(NativeDQN::FileBytes == 103024);            // schema 3: 52-byte header, 56 inputs
    CHECK(NativeDQN::Schema2FileBytes == 102512);     // schema 2: 52-byte header, 55 inputs
    CHECK(NativeDQN::LegacyFileBytes == 102508);      // v1 file (schema 1): 48-byte header, 55 inputs
    CHECK(NativeDQN::StateSchema == 3 && RLConfig::PREVIOUS_STATE_SCHEMA == 2 && RLConfig::LEGACY_STATE_SCHEMA == 1);
    // CRC-32 check value from the CRC catalogue ("123456789" -> 0xCBF43926)
    const char* s = "123456789";
    CHECK(NativeDQN::crc32(reinterpret_cast<const std::uint8_t*>(s), 9) == 0xCBF43926u);
}

void testFormatLayout() {
    NativeDQN::Parameters p = zeroParams();
    p.w1[0] = 1.0f;          // 0x3F800000 -> bytes 00 00 80 3F (little-endian)
    p.b3[O - 1] = -2.0f;     // last payload float, 0xC0000000 -> 00 00 00 C0
    const auto b = NativeDQN::serialize(p);
    CHECK(b.size() == NativeDQN::FileBytes);
    CHECK(std::memcmp(b.data(), "HYDNDQN\0", 8) == 0);
    auto u32 = [&](std::size_t off) {
        return std::uint32_t(b[off]) | std::uint32_t(b[off+1]) << 8 |
               std::uint32_t(b[off+2]) << 16 | std::uint32_t(b[off+3]) << 24;
    };
    CHECK(u32(8) == 2);                       // version
    CHECK(u32(12) == 1);                      // dtype float32
    CHECK(u32(16) == 3);                      // layers
    CHECK(u32(20) == 56 && u32(24) == 128 && u32(28) == 128 && u32(32) == 15);
    CHECK(u32(36) == NativeDQN::PayloadBytes && u32(40) == 0);   // uint64 LE
    CHECK(u32(44) == NativeDQN::crc32(b.data() + 52, NativeDQN::PayloadBytes));
    CHECK(u32(48) == 3);                      // state schema
    CHECK(b[52] == 0x00 && b[53] == 0x00 && b[54] == 0x80 && b[55] == 0x3F);
    const std::size_t last = b.size() - 4;
    CHECK(b[last] == 0x00 && b[last+1] == 0x00 && b[last+2] == 0x00 && b[last+3] == 0xC0);
}

void testKnownValuesAndReLU() {
    NativeDQN::Parameters p = zeroParams();
    p.w1[0 * I + 0] = 2.f;        // h1[0] = relu(2*x0)
    p.w2[0 * H + 0] = 3.f;        // h2[0] = relu(3*h1[0])
    p.w3[1 * H + 0] = 4.f;   // q[1] = 4*h2[0]
    p.b3[2] = 1.f;                // q[2] = 1
    NativeDQN m;
    m.set_parameters(p);
    std::vector<float> s(I, 0.f);
    s[0] = 1.f;
    auto q = m.q_values(s);
    CHECK(std::abs(q[1] - 24.f) < 1e-6f);     // 4 * 3 * 2
    CHECK(std::abs(q[2] - 1.f)  < 1e-6f);
    CHECK(m.choose_action(s) == 1);
    s[0] = -1.f;                              // relu(-2) = 0 -> only bias survives
    q = m.q_values(s);
    CHECK(q[1] == 0.f);
    CHECK(m.choose_action(s) == 2);

    // ReLU after the SECOND layer: make h2 pre-activation negative via bias.
    NativeDQN::Parameters p2 = zeroParams();
    p2.w1[0] = 1.f;               // h1[0] = relu(x0) = 1
    p2.w2[0] = 1.f; p2.b2[0] = -5.f;          // h2[0] = relu(1 - 5) = 0
    p2.w3[0 * H + 0] = 100.f;     // would give q[0] = -400 if ReLU were skipped
    p2.b3[0] = 0.5f;
    NativeDQN m2; m2.set_parameters(p2);
    s.assign(I, 0.f); s[0] = 1.f;
    CHECK(std::abs(m2.q_values(s)[0] - 0.5f) < 1e-6f);
    // ... and after the FIRST layer: pre-activation negative via bias.
    NativeDQN::Parameters p3 = zeroParams();
    p3.w1[0] = 1.f; p3.b1[0] = -3.f;          // h1[0] = relu(1 - 3) = 0
    p3.w2[0] = 50.f; p3.b2[0] = 0.f;          // would be -100 -> relu -> 0 anyway
    p3.w2[1 * H + 0] = -50.f; p3.b2[1] = 0.f; // h2[1] = relu(-50*h1[0])
    p3.w3[0 * H + 1] = 7.f;
    NativeDQN m3; m3.set_parameters(p3);
    CHECK(m3.q_values(s)[0] == 0.f);
}

void testTensorOrientation() {
    // Non-square layers expose any transpose mistake: route x[7] -> h1[3] -> h2[5] -> q[9].
    NativeDQN::Parameters p = zeroParams();
    p.w1[3 * I + 7] = 1.f;
    p.w2[5 * H + 3] = 1.f;
    p.w3[9 * H + 5] = 1.f;
    NativeDQN m; m.set_parameters(p);
    std::vector<float> s(I, 0.f);
    s[7] = 0.25f;
    const auto q = m.q_values(s);
    for (std::size_t a = 0; a < O; ++a)
        CHECK(q[a] == (a == 9 ? 0.25f : 0.f));
    CHECK(m.choose_action(s) == 9);
}

void testActionMapping() {
    // Every action index 0..14 must be selectable and map to itself.
    for (std::size_t a = 0; a < O; ++a) {
        NativeDQN::Parameters p = zeroParams();
        p.b3[a] = 1.f;
        NativeDQN m; m.set_parameters(p);
        CHECK(m.choose_action(std::vector<float>(I, 0.f)) == static_cast<int>(a));
    }
}

void testTieBreak() {
    NativeDQN m; m.set_parameters(zeroParams());          // all Q = 0
    CHECK(m.choose_action(std::vector<float>(I, 0.3f)) == 0);
    NativeDQN::QValues q{}; q[4] = 2.f; q[9] = 2.f; q[12] = 1.f;
    CHECK(NativeDQN::argmax(q) == 4);                      // first of equal maxima
}

void testReferenceAgreement() {
    std::mt19937 rng(7);
    for (float scale : {0.05f, 0.3f, 1.0f}) {
        NativeDQN::Parameters p = randomParams(11, scale);
        NativeDQN m; m.set_parameters(p);
        double worst = 0;
        for (int t = 0; t < 300; ++t) {
            const auto s = randomState(rng);
            const auto q = m.q_values(s);
            const auto r = referenceQ(p, s);
            for (std::size_t a = 0; a < O; ++a) worst = std::max(worst, std::abs(q[a] - r[a]));
        }
        // float32 vs float64 reference; scale-dependent magnitude but tiny
        CHECK(worst < 1e-4 * std::max(1.0f, scale * scale * 20.f));
        std::cout << "  [ref] scale " << scale << ": max |native - float64| = " << worst << "\n";
    }
}

void testRoundTrip() {
    const NativeDQN::Parameters p = randomParams(3, 0.2f);
    NativeDQN a; a.set_parameters(p);

    const std::string path = tempPath("roundtrip.bin");
    NativeDQN::save_model(path, p);
    CHECK(std::filesystem::exists(path));
    CHECK(!std::filesystem::exists(path + ".tmp"));
    CHECK(std::filesystem::file_size(path) == NativeDQN::FileBytes);

    NativeDQN b; b.load_model(path);
    const auto pb = b.parameters();
    CHECK(pb.w1 == p.w1 && pb.b1 == p.b1 && pb.w2 == p.w2 && pb.b2 == p.b2 &&
          pb.w3 == p.w3 && pb.b3 == p.b3);

    // re-save -> byte-identical file (deterministic format)
    const std::string path2 = tempPath("roundtrip2.bin");
    NativeDQN::save_model(path2, pb);
    std::ifstream f1(path, std::ios::binary), f2(path2, std::ios::binary);
    std::stringstream s1, s2; s1 << f1.rdbuf(); s2 << f2.rdbuf();
    CHECK(s1.str() == s2.str());

    // stream loader agrees with file loader
    std::ifstream in(path, std::ios::binary);
    NativeDQN c; c.load_from_stream(in);
    std::mt19937 rng(5);
    for (int t = 0; t < 20; ++t) {
        const auto s = randomState(rng);
        CHECK(a.q_values(s) == b.q_values(s));
        CHECK(a.q_values(s) == c.q_values(s));
    }
    std::filesystem::remove(path);
    std::filesystem::remove(path2);
}

void testRejectsBadFiles() {
    const auto good = NativeDQN::serialize(randomParams(1, 0.1f));
    std::string msg;

    CHECK(loadFails({}));
    CHECK(loadFails(std::vector<std::uint8_t>(10, 0)));
    CHECK(loadFails(std::vector<std::uint8_t>(good.begin(), good.begin() + 47)));   // short header
    CHECK(loadFails(std::vector<std::uint8_t>(good.begin(), good.begin() + 50)));   // header cut inside the schema field

    { auto b = good; b[0] = 'X';                CHECK(loadFails(b, &msg)); CHECK(contains(msg, "signature")); }
    { auto b = good; putU32(b, 8, 3);           CHECK(loadFails(b, &msg)); CHECK(contains(msg, "version")); }
    { auto b = good; putU32(b, 8, 0);           CHECK(loadFails(b)); }
    { auto b = good; putU32(b, 12, 2);          CHECK(loadFails(b, &msg)); CHECK(contains(msg, "dtype")); }
    { auto b = good; putU32(b, 16, 4);          CHECK(loadFails(b, &msg)); CHECK(contains(msg, "layers")); }
    { auto b = good; putU32(b, 20, 54);         CHECK(loadFails(b, &msg)); CHECK(contains(msg, "architecture")); }
    { auto b = good; putU32(b, 24, 64);         CHECK(loadFails(b, &msg)); CHECK(contains(msg, "56-64-128-15")); }
    { auto b = good; putU32(b, 32, 14);         CHECK(loadFails(b, &msg)); CHECK(contains(msg, "architecture")); }
    { auto b = good; putU64(b, 36, NativeDQN::PayloadBytes - 4); CHECK(loadFails(b, &msg)); CHECK(contains(msg, "payload")); }
    { auto b = good; b.pop_back();              CHECK(loadFails(b, &msg)); CHECK(contains(msg, "truncated")); }
    { auto b = good; b.push_back(0);            CHECK(loadFails(b, &msg)); CHECK(contains(msg, "trailing")); }
    { auto b = good; b[60] ^= 0x01;             CHECK(loadFails(b, &msg)); CHECK(contains(msg, "checksum")); }
    { auto b = good; putU32(b, 44, 0xDEADBEEF); CHECK(loadFails(b, &msg)); CHECK(contains(msg, "checksum")); }

    // Non-finite weights with a *valid* checksum must still be rejected.
    for (std::uint32_t bits : {0x7FC00000u /*NaN*/, 0x7F800000u /*+Inf*/, 0xFF800000u /*-Inf*/}) {
        auto b = good;
        putU32(b, NativeDQN::HeaderBytes + 4 * 1000, bits);
        fixCrc(b);
        CHECK(loadFails(b, &msg));
        CHECK(contains(msg, "non-finite"));
    }
    // ... in the very last bias too
    { auto b = good; putU32(b, b.size() - 4, 0x7FC00000u); fixCrc(b); CHECK(loadFails(b, &msg)); }

    // Parameters with wrong tensor sizes / non-finite values are rejected before use.
    { auto p = zeroParams(); p.w2.pop_back();
      NativeDQN m; CHECK(throwsAs<std::invalid_argument>([&] { m.set_parameters(p); })); }
    { auto p = zeroParams(); p.b1[3] = std::numeric_limits<float>::quiet_NaN();
      NativeDQN m; CHECK(throwsAs<NativeModelError>([&] { m.set_parameters(p); }));
      CHECK(!m.is_loaded()); }
    { auto p = zeroParams(); p.b1.clear();
      CHECK(throwsAs<std::invalid_argument>([&] { NativeDQN::serialize(p); })); }
}

// ── State schema (observation layout) compatibility ───────────────────────────
// Build a legacy v1 file (48-byte header, no schema field) from a v2 file.
std::vector<std::uint8_t> toLegacyV1(const std::vector<std::uint8_t>& v2) {
    std::vector<std::uint8_t> b(v2.begin(), v2.begin() + 48);
    putU32(b, 8, 1);
    b.insert(b.end(), v2.begin() + 52, v2.end());
    return b;
}

void testStateSchema() {
    const auto p = randomParams(5, 0.2f);          // schema 3: 56 inputs
    const auto lp = legacyParams(5, 0.2f);         // schema 1/2: 55 inputs
    std::string msg;
    NativeDQN::LoadOptions legacyOk; legacyOk.allowLegacySchema = true;

    // current schema: loads, and the schema and input width are reported
    NativeDQN ok; { const auto bytes = NativeDQN::serialize(p); ok.load_from_bytes(bytes.data(), bytes.size()); }
    CHECK(ok.state_schema() == 3 && ok.input_dim() == 56);

    // writing a model whose schema does not match its input width is refused
    CHECK(throwsAs<std::invalid_argument>([&] { NativeDQN::serialize(p, 2); }));
    CHECK(throwsAs<std::invalid_argument>([&] { NativeDQN::serialize(lp, 3); }));

    // a file with a foreign schema tag is rejected with a schema message, even with legacy loading on
    // when its width does not belong to that schema
    for (unsigned bad : {1u, 2u, 0u, 99u}) {
        auto b = NativeDQN::serialize(p); putU32(b, 48, bad);
        NativeDQN m;
        CHECK(throwsAs<NativeModelError>([&] { m.load_from_bytes(b.data(), b.size()); }, &msg));
        CHECK(contains(msg, "state schema"));
        CHECK(!m.is_loaded());
        CHECK(throwsAs<NativeModelError>([&] { m.load_from_bytes(b.data(), b.size(), legacyOk); }));   // 56-wide file under an old tag
        CHECK(!m.is_loaded());
    }
    // THE schema-2 model must never be loaded as schema 3: strict load rejects it, legacy load reads it as schema 2
    for (unsigned old : {1u, 2u}) {
        const auto b = NativeDQN::serialize(lp, old);
        CHECK(b.size() == NativeDQN::Schema2FileBytes);
        NativeDQN strict;
        CHECK(throwsAs<NativeModelError>([&] { strict.load_from_bytes(b.data(), b.size()); }, &msg));
        CHECK(contains(msg, "incompatible state schema") && contains(msg, ("observation schema " + std::to_string(old)).c_str()));
        CHECK(!strict.is_loaded());
        NativeDQN m; m.load_from_bytes(b.data(), b.size(), legacyOk);
        CHECK(m.is_loaded() && m.state_schema() == old && m.input_dim() == 55);
        CHECK(m.parameters().w1 == lp.w1);
        std::mt19937 rng(7);
        const auto s55 = randomState(rng, 55);
        CHECK(m.q_values(s55).size() == O);
        CHECK(throwsAs<std::invalid_argument>([&] { m.q_values(randomState(rng, 56)); }));      // a 55-input net refuses 56 features
        CHECK(throwsAs<std::invalid_argument>([&] { ok.q_values(randomState(rng, 55)); }));     // and vice versa
    }
    // a schema-3 tag on a 55-wide file (or any other mix) is an architecture error
    { auto b = NativeDQN::serialize(lp, 2); putU32(b, 48, 3); NativeDQN m;
      CHECK(throwsAs<NativeModelError>([&] { m.load_from_bytes(b.data(), b.size()); }, &msg)); CHECK(contains(msg, "architecture")); }
    // the original v1 file layout: schema 1 by definition (55 inputs)
    {
        const auto v1 = toLegacyV1(NativeDQN::serialize(lp, 1));
        CHECK(v1.size() == NativeDQN::LegacyFileBytes);
        NativeDQN m;
        CHECK(throwsAs<NativeModelError>([&] { m.load_from_bytes(v1.data(), v1.size()); }, &msg));
        CHECK(contains(msg, "schema 1") && contains(msg, "legacy"));
        CHECK(!m.is_loaded());
        m.load_from_bytes(v1.data(), v1.size(), legacyOk);
        CHECK(m.is_loaded() && m.state_schema() == 1 && m.input_dim() == 55);
        std::mt19937 rng(3);
        NativeDQN cur; cur.set_parameters(lp, 2);
        const auto s = randomState(rng, 55);
        CHECK(m.q_values(s) == cur.q_values(s));          // same weights => same function
        // a truncated / padded / corrupt v1 file is still rejected when legacy loading is allowed
        auto t = v1; t.pop_back();      CHECK(throwsAs<NativeModelError>([&] { NativeDQN x; x.load_from_bytes(t.data(), t.size(), legacyOk); }));
        auto u = v1; u.push_back(0);    CHECK(throwsAs<NativeModelError>([&] { NativeDQN x; x.load_from_bytes(u.data(), u.size(), legacyOk); }));
        auto c = v1; c[100] ^= 1;       CHECK(throwsAs<NativeModelError>([&] { NativeDQN x; x.load_from_bytes(c.data(), c.size(), legacyOk); }));
    }
    // set_parameters keeps the schema it is given, and refuses a schema that does not fit the width
    { NativeDQN m; m.set_parameters(lp, 1); CHECK(m.state_schema() == 1); NativeDQN n; n.set_parameters(p); CHECK(n.state_schema() == 3);
      NativeDQN bad; CHECK(throwsAs<std::invalid_argument>([&] { bad.set_parameters(p, 2); })); CHECK(!bad.is_loaded()); }
    // header-only peek used by the training/export overwrite guards
    {
        const std::string cur = tempPath("peek_cur.bin"), leg = tempPath("peek_leg.bin"), s2 = tempPath("peek_s2.bin"), v1p = tempPath("peek_v1.bin"), junk = tempPath("peek_junk.bin");
        NativeDQN::save_model(cur, p); NativeDQN::save_model(leg, lp, 1); NativeDQN::save_model(s2, lp, 2);
        { const auto v1 = toLegacyV1(NativeDQN::serialize(lp, 1)); std::ofstream f(v1p, std::ios::binary); f.write(reinterpret_cast<const char*>(v1.data()), std::streamsize(v1.size())); }
        { std::ofstream f(junk, std::ios::binary); f << "not a model at all, just text........................................"; }
        CHECK(NativeDQN::peek_state_schema(cur) == 3);
        CHECK(NativeDQN::peek_state_schema(leg) == 1);
        CHECK(NativeDQN::peek_state_schema(s2) == 2);
        CHECK(NativeDQN::peek_state_schema(v1p) == 1);
        CHECK(NativeDQN::peek_state_schema(junk) == -1);
        CHECK(NativeDQN::peek_state_schema(tempPath("missing.bin")) == -1);
        for (const auto& f : {cur, leg, s2, v1p, junk}) std::filesystem::remove(f);
    }
    // round trip keeps the schema tag byte-for-byte
    for (unsigned old : {1u, 2u}) {
        const std::string a = tempPath("rt_s.bin"), b = tempPath("rt_sb.bin");
        NativeDQN::save_model(a, lp, old);
        NativeDQN m; m.load_model(a, legacyOk);
        NativeDQN::save_model(b, m.parameters(), m.state_schema());
        std::ifstream f1(a, std::ios::binary), f2(b, std::ios::binary);
        std::stringstream s1, s2; s1 << f1.rdbuf(); s2 << f2.rdbuf();
        CHECK(s1.str() == s2.str());
        std::filesystem::remove(a); std::filesystem::remove(b);
    }
}

void testFileErrors() {
    std::string msg;
    NativeDQN m;
    CHECK(throwsAs<NativeModelError>([&] { m.load_model(tempPath("does_not_exist.bin")); }, &msg));
    CHECK(contains(msg, "cannot open"));
    CHECK(!m.is_loaded());
    // Directory in place of a model
    CHECK(throwsAs<NativeModelError>([&] { m.load_model(std::filesystem::temp_directory_path().string()); }));
    // Zero-byte file
    const std::string empty = tempPath("empty.bin");
    { std::ofstream(empty, std::ios::binary); }
    CHECK(throwsAs<NativeModelError>([&] { m.load_model(empty); }, &msg));
    CHECK(contains(msg, "too small"));
    std::filesystem::remove(empty);
    // Garbage text file; message names the file
    const std::string junk = tempPath("junk.bin");
    { std::ofstream f(junk, std::ios::binary); f << std::string(NativeDQN::FileBytes, 'z'); }
    CHECK(throwsAs<NativeModelError>([&] { m.load_model(junk); }, &msg));
    CHECK(contains(msg, junk.c_str()));
    std::filesystem::remove(junk);
    // A legacy PyTorch .pt-style zip must not load
    const std::string zip = tempPath("fake.pt");
    { std::ofstream f(zip, std::ios::binary); f << "PK\x03\x04" << std::string(108000, 'q'); }
    CHECK(throwsAs<NativeModelError>([&] { m.load_model(zip); }));
    std::filesystem::remove(zip);
    // save_model into a nonexistent directory fails cleanly and leaves nothing behind
    const std::string bad = (std::filesystem::temp_directory_path() / "no_such_dir_xyz" / "m.bin").string();
    CHECK(throwsAs<NativeModelError>([&] { NativeDQN::save_model(bad, zeroParams()); }));
}

void testFailedLoadKeepsPreviousModel() {
    const NativeDQN::Parameters p = randomParams(21, 0.2f);
    NativeDQN m; m.set_parameters(p);
    std::mt19937 rng(9);
    const auto s = randomState(rng);
    const auto before = m.q_values(s);

    auto bad = NativeDQN::serialize(randomParams(22, 0.2f));
    bad[100] ^= 0xFF;
    CHECK(throwsAs<NativeModelError>([&] { m.load_from_bytes(bad.data(), bad.size()); }));
    CHECK(throwsAs<NativeModelError>([&] { m.load_model(tempPath("nope.bin")); }));
    CHECK(m.is_loaded());
    CHECK(m.q_values(s) == before);
}

void testInputValidation() {
    NativeDQN unloaded;
    CHECK(throwsAs<std::runtime_error>([&] { unloaded.q_values(std::vector<float>(I)); }));
    CHECK(throwsAs<std::runtime_error>([&] { unloaded.parameters(); }));

    NativeDQN m; m.set_parameters(randomParams(2, 0.1f));
    for (std::size_t n : {std::size_t(0), std::size_t(1), I - 1, I + 1, std::size_t(1000)})
        CHECK(throwsAs<std::invalid_argument>([&] { m.q_values(std::vector<float>(n, 0.f)); }));
    CHECK(throwsAs<std::invalid_argument>([&] { m.q_values(nullptr, I); }));
    for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()}) {
        std::vector<float> s(I, 0.1f);
        s[54] = bad;
        CHECK(throwsAs<std::invalid_argument>([&] { m.choose_action(s); }));
        s[54] = 0.1f; s[0] = bad;
        CHECK(throwsAs<std::invalid_argument>([&] { m.choose_action(s); }));
    }
    // Overflowing network: finite weights, non-finite Q -> reported, not returned.
    NativeDQN::Parameters big = zeroParams();
    big.w1[0] = 3e38f; big.w2[0] = 3e38f; big.w3[0] = 3e38f;
    NativeDQN mb; mb.set_parameters(big);
    std::vector<float> s(I, 0.f); s[0] = 1.f;
    CHECK(throwsAs<std::runtime_error>([&] { mb.q_values(s); }));
}

void testDeterminismAndInstances() {
    const NativeDQN::Parameters p = randomParams(4, 0.25f);
    NativeDQN a, b; a.set_parameters(p); b.set_parameters(p);
    std::mt19937 rng(77);
    for (int t = 0; t < 200; ++t) {
        const auto s = randomState(rng);
        const auto q0 = a.q_values(s);
        for (int rep = 0; rep < 5; ++rep) CHECK(a.q_values(s) == q0);       // bitwise repeatable
        CHECK(b.q_values(s) == q0);                                         // independent instance
        CHECK(a.choose_action(s) == NativeDQN::argmax(q0));
        const int act = a.choose_action(s);
        CHECK(act >= 0 && act < static_cast<int>(O));
    }
    // Boundary-ish inputs never produce invalid output
    for (float v : {0.f, 1.f, -1.f, 1e-30f, -1e-30f, 1e6f}) {
        const auto q = a.q_values(std::vector<float>(I, v));
        for (float x : q) CHECK(std::isfinite(x));
    }
}

} // namespace

int main() {
    std::srand(12345);
    struct T { const char* name; void (*fn)(); };
    const T tests[] = {
        {"constants/CRC",              testConstants},
        {"format layout (LE bytes)",   testFormatLayout},
        {"known values + ReLU",        testKnownValuesAndReLU},
        {"tensor orientation",         testTensorOrientation},
        {"action mapping 0..14",       testActionMapping},
        {"argmax tie-breaking",        testTieBreak},
        {"float64 reference",          testReferenceAgreement},
        {"save/load round trip",       testRoundTrip},
        {"rejects malformed models",   testRejectsBadFiles},
        {"state schema compatibility", testStateSchema},
        {"file-level errors",          testFileErrors},
        {"failed load keeps model",    testFailedLoadKeepsPreviousModel},
        {"input validation",           testInputValidation},
        {"determinism/instances",      testDeterminismAndInstances},
    };
    for (const auto& t : tests) {
        const int before = g_failures;
        try {
            t.fn();
        } catch (const std::exception& e) {
            ++g_failures;
            std::cerr << "FAIL (exception) in " << t.name << ": " << e.what() << "\n";
        }
        std::cout << (g_failures == before ? "[ ok ] " : "[FAIL] ") << t.name << "\n";
    }
    std::cout << g_checks << " checks, " << g_failures << " failure(s)\n";
    return g_failures == 0 ? 0 : 1;
}
