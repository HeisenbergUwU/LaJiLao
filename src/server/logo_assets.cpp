#include "logo_assets.hpp"

namespace lajilao::server::logo
{
    const char *svg()
    {
        return R"LAJILAO_LOGO(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" role="img" aria-label="Lajilao"><title>Lajilao</title><rect width="64" height="64" rx="14" fill="#111111"/><path d="M13 15h9v20h14v9H13z" fill="#ffffff"/><rect x="39" y="20" width="8" height="24" rx="2" fill="#10b981"/><rect x="50" y="20" width="8" height="24" rx="2" fill="#10b981"/></svg>)LAJILAO_LOGO";
    }
}
