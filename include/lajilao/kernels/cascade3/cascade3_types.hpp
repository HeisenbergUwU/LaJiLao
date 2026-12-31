#pragma once

#include <cstdint>

namespace lajilao::models::cascade3
{
    struct alignas(4) Q81Block
    {
        uint16_t d;
        uint16_t s;
        int8_t qs[32];
    };
    static_assert(sizeof(Q81Block) == 36, "Q8_1 block must be 36 bytes");
} // namespace lajilao::models::cascade3
