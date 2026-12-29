#pragma once

#include <string>

namespace lajilao::server
{
    // One optional control field parsed from POST /api/gpu/control.
    // present == false: field omitted, leave hardware unchanged.
    // automatic == true: field is null, restore default/auto.
    struct GpuControlValue
    {
        bool present = false;
        bool automatic = false;
        double value = 0.0;
    };

    struct GpuControlRequest
    {
        bool all = false;
        int gpu = 0;
        GpuControlValue power;
        GpuControlValue clock;
        GpuControlValue fan;
    };

    bool parse_gpu_control_request(const std::string &body, GpuControlRequest &out,
                                   std::string &error);
}
