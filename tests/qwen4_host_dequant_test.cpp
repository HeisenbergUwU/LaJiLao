#include "lajilao/models/qwen4/qwen4_host_dequant.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>

namespace hd = lajilao::models::qwen4::host_dequant;

static int failures = 0;

static void check_near(const char *what, float got, float want)
{
    if (std::fabs(got - want) > 1e-6f)
    {
        std::cerr << "FAIL " << what << ": got " << got << " want " << want << "\n";
        ++failures;
    }
}

int main()
{
    if (hd::bf16_to_float(0x3F80u) != 1.0f)
    {
        std::cerr << "FAIL bf16_to_float(1.0)\n";
        ++failures;
    }
    if (hd::float_to_half(1.0f) != 0x3C00u || hd::float_to_half(-2.0f) != 0xC000u)
    {
        std::cerr << "FAIL float_to_half\n";
        ++failures;
    }

    // Q8_0: two 32-value blocks, scales 0.5 and 1.0.
    uint8_t q8[68]{};
    const uint16_t d0 = 0x3800u; // 0.5 in F16
    const uint16_t d1 = 0x3C00u; // 1.0 in F16
    std::memcpy(q8, &d0, 2);
    for (int i = 0; i < 32; ++i)
        q8[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
    std::memcpy(q8 + 34, &d1, 2);
    for (int i = 0; i < 32; ++i)
        q8[36 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
    float out[64]{};
    hd::q8_0_row(q8, 64, out);
    for (int i = 0; i < 32; ++i)
    {
        check_near("q8_0 block0", out[i], static_cast<float>(i - 16) * 0.5f);
        check_near("q8_0 block1", out[32 + i], static_cast<float>(i - 16));
    }

    // Q5_0: d=1, low-half bit0 and high-half bit16 set, qs[j]=0x10.
    uint8_t q5[22]{};
    const uint16_t one = 0x3C00u;
    const uint32_t qh = (1u << 0) | (1u << 16);
    std::memcpy(q5, &one, 2);
    std::memcpy(q5 + 2, &qh, 4);
    for (int j = 0; j < 16; ++j)
        q5[6 + j] = 0x10u;
    hd::q5_0_row(q5, 32, out);
    check_near("q5_0 low0", out[0], 0.0f);
    check_near("q5_0 high0", out[16], 1.0f);
    for (int j = 1; j < 16; ++j)
    {
        check_near("q5_0 low", out[j], -16.0f);
        check_near("q5_0 high", out[16 + j], -15.0f);
    }

    // IQ4_NL: d=0.5, all low nibbles 0 (-127), all high nibbles 1 (-104).
    uint8_t iq[18]{};
    const uint16_t half = 0x3800u;
    std::memcpy(iq, &half, 2);
    for (int j = 0; j < 16; ++j)
        iq[2 + j] = 0x10u;
    hd::iq4_nl_row(iq, 32, out);
    for (int j = 0; j < 16; ++j)
    {
        check_near("iq4_nl low", out[j], -127.0f * 0.5f);
        check_near("iq4_nl high", out[16 + j], -104.0f * 0.5f);
    }

    if (failures == 0)
    {
        std::cout << "host_dequant_test: PASS\n";
        return 0;
    }
    return 1;
}
