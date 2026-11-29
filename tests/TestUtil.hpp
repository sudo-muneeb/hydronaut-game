#pragma once
// Minimal test helpers shared by the C++ tests (no framework dependency).
#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace testutil {
inline int g_failures = 0;
inline int g_checks   = 0;
}

#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++testutil::g_checks;                                                         \
        if (!(cond)) {                                                                \
            ++testutil::g_failures;                                                   \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "\n";   \
        }                                                                             \
    } while (0)

#define CHECK_MSG(cond, msg)                                                          \
    do {                                                                              \
        ++testutil::g_checks;                                                         \
        if (!(cond)) {                                                                \
            ++testutil::g_failures;                                                   \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond "  -- " << (msg) << "\n"; \
        }                                                                             \
    } while (0)

#define CHECK_NEAR(a, b, tol) CHECK(std::abs(double(a) - double(b)) <= double(tol))

template <class Ex>
bool throwsAs(const std::function<void()>& fn, std::string* msg = nullptr) {
    try { fn(); } catch (const Ex& e) { if (msg) *msg = e.what(); return true; }
    catch (...) { return false; }
    return false;
}

struct TestCase { const char* name; void (*fn)(); };

inline int runTests(const std::vector<TestCase>& tests) {
    for (const auto& t : tests) {
        const int before = testutil::g_failures;
        try {
            t.fn();
        } catch (const std::exception& e) {
            ++testutil::g_failures;
            std::cerr << "FAIL (exception) in " << t.name << ": " << e.what() << "\n";
        }
        std::cout << (testutil::g_failures == before ? "[ ok ] " : "[FAIL] ") << t.name << "\n";
    }
    std::cout << testutil::g_checks << " checks, " << testutil::g_failures << " failure(s)\n";
    return testutil::g_failures == 0 ? 0 : 1;
}
