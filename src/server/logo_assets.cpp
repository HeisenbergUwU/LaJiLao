#include "lajilao/server/logo_assets.hpp"
#include "logo_png.hpp"

namespace lajilao::server::logo
{
    const unsigned char *png()
    {
        return kPng;
    }

    std::size_t png_size()
    {
        return kPngSize;
    }

    const unsigned char *favicon_png()
    {
        return kFaviconPng;
    }

    std::size_t favicon_png_size()
    {
        return kFaviconPngSize;
    }
}
