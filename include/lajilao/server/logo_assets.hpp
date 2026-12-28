#pragma once

#include <cstddef>

namespace lajilao::server::logo
{
    const unsigned char *png();
    std::size_t png_size();
    const unsigned char *favicon_png();
    std::size_t favicon_png_size();
}
