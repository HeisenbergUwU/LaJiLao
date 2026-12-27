#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <mutex>
#include <vector>

namespace lajilao::server
{

    // Low-overhead host sampler for CPU utilization, memory and root-disk usage.
    class SystemMonitor
    {
    public:
        SystemMonitor();
        nlohmann::json snapshot();

    private:
        std::mutex mu_;
        uint64_t prev_total_ = 0;
        uint64_t prev_idle_ = 0;
        std::vector<uint64_t> prev_core_total_;
        std::vector<uint64_t> prev_core_idle_;
        bool has_prev_ = false;
    };

} // namespace lajilao::server
