#include "lajilao/server/gpu_control.hpp"

#include <cmath>
#include <nlohmann/json.hpp>
#include <string>

namespace lajilao::server
{
    namespace
    {
        bool parse_field(const nlohmann::json &body, const char *key, GpuControlValue &out,
                         std::string &error)
        {
            const auto it = body.find(key);
            if (it == body.end())
                return true;
            out.present = true;
            if (it->is_null())
            {
                out.automatic = true;
                return true;
            }
            if (!it->is_number())
            {
                error = std::string(key) + " must be a number or null";
                return false;
            }
            const double value = it->get<double>();
            if (!std::isfinite(value))
            {
                error = std::string(key) + " must be finite";
                return false;
            }
            out.value = value;
            return true;
        }

        bool require_integer_range(const char *key, const GpuControlValue &field, double min_value,
                                   double max_value, std::string &error)
        {
            if (!field.present || field.automatic)
                return true;
            if (std::fabs(field.value - std::round(field.value)) > 1e-6 ||
                field.value < min_value || field.value > max_value)
            {
                error = std::string(key) + " must be an integer in [" + std::to_string(static_cast<long long>(min_value)) +
                        ", " + std::to_string(static_cast<long long>(max_value)) + "]";
                return false;
            }
            return true;
        }
    }

    bool parse_gpu_control_request(const std::string &body, GpuControlRequest &out,
                                   std::string &error)
    {
        out = GpuControlRequest{};
        error.clear();
        nlohmann::json json;
        try
        {
            json = nlohmann::json::parse(body);
        }
        catch (...)
        {
            error = "invalid JSON body";
            return false;
        }
        if (!json.is_object())
        {
            error = "request body must be a JSON object";
            return false;
        }
        const auto gpu_it = json.find("gpu");
        if (gpu_it == json.end())
        {
            error = "missing gpu";
            return false;
        }
        if (gpu_it->is_string())
        {
            if (gpu_it->get<std::string>() != "all")
            {
                error = "gpu must be a non-negative integer or \"all\"";
                return false;
            }
            out.all = true;
        }
        else if (gpu_it->is_number_integer())
        {
            const long long index = gpu_it->get<long long>();
            if (index < 0 || index > 64)
            {
                error = "gpu index out of range";
                return false;
            }
            out.gpu = static_cast<int>(index);
        }
        else
        {
            error = "gpu must be a non-negative integer or \"all\"";
            return false;
        }

        if (!parse_field(json, "power_limit_w", out.power, error) ||
            !parse_field(json, "clock_mhz", out.clock, error) ||
            !parse_field(json, "fan_percent", out.fan, error))
            return false;

        if (!out.power.present && !out.clock.present && !out.fan.present)
        {
            error = "no control fields provided";
            return false;
        }
        if (!require_integer_range("power_limit_w", out.power, 1.0, 10000.0, error))
            return false;
        if (!require_integer_range("clock_mhz", out.clock, 1.0, 10000.0, error))
            return false;
        if (!require_integer_range("fan_percent", out.fan, 0.0, 100.0, error))
            return false;
        return true;
    }
}
