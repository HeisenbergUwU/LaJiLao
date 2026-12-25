#include "system_monitor.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/statvfs.h>
#include <sys/utsname.h>
#include <unistd.h>

namespace lajilao::server
{
    namespace
    {
        bool read_cpu_jiffies(uint64_t &total, uint64_t &idle)
        {
            std::ifstream f("/proc/stat");
            std::string line;
            if (!f || !std::getline(f, line) || line.rfind("cpu ", 0) != 0)
                return false;
            std::istringstream in(line.substr(4));
            uint64_t vals[8] = {};
            for (uint64_t &v : vals)
                if (!(in >> v))
                    return false;
            total = 0;
            for (uint64_t v : vals)
                total += v;
            idle = vals[3] + vals[4]; // idle + iowait
            return total > 0;
        }

        std::string read_cpu_model()
        {
            std::ifstream f("/proc/cpuinfo");
            std::string line;
            while (std::getline(f, line))
            {
                if (line.rfind("model name", 0) == 0)
                {
                    const size_t colon = line.find(':');
                    if (colon != std::string::npos)
                    {
                        std::string value = line.substr(colon + 1);
                        while (!value.empty() && (value.front() == ' ' || value.front() == '\t'))
                            value.erase(value.begin());
                        return value;
                    }
                }
            }
            return {};
        }

        void read_loadavg(double &l1, double &l5, double &l15)
        {
            std::ifstream f("/proc/loadavg");
            if (f)
                f >> l1 >> l5 >> l15;
        }

        bool read_memory(double &total_mb, double &avail_mb)
        {
            std::ifstream f("/proc/meminfo");
            if (!f)
                return false;
            std::string line;
            double total_kb = 0.0, avail_kb = 0.0, free_kb = 0.0;
            bool have_total = false, have_avail = false;
            while (std::getline(f, line))
            {
                std::istringstream in(line);
                std::string key;
                double value = 0.0;
                in >> key >> value;
                if (key == "MemTotal:")
                {
                    total_kb = value;
                    have_total = true;
                }
                else if (key == "MemAvailable:")
                {
                    avail_kb = value;
                    have_avail = true;
                }
                else if (key == "MemFree:")
                {
                    free_kb = value;
                }
            }
            if (!have_total)
                return false;
            if (!have_avail)
                avail_kb = free_kb;
            total_mb = total_kb / 1024.0;
            avail_mb = avail_kb / 1024.0;
            return true;
        }

        bool read_disk(double &total_mb, double &used_mb, double &free_mb)
        {
            struct statvfs st{};
            if (::statvfs("/", &st) != 0 || st.f_frsize == 0 || st.f_blocks == 0)
                return false;
            const double fr = static_cast<double>(st.f_frsize);
            total_mb = static_cast<double>(st.f_blocks) * fr / (1024.0 * 1024.0);
            free_mb = static_cast<double>(st.f_bavail) * fr / (1024.0 * 1024.0);
            used_mb = static_cast<double>(st.f_blocks - st.f_bfree) * fr / (1024.0 * 1024.0);
            return true;
        }

        std::string host_name()
        {
            char buf[256] = {};
            if (::gethostname(buf, sizeof(buf) - 1) != 0)
                return {};
            return buf;
        }
    } // namespace

    SystemMonitor::SystemMonitor()
    {
        uint64_t total = 0, idle = 0;
        if (read_cpu_jiffies(total, idle))
        {
            prev_total_ = total;
            prev_idle_ = idle;
            has_prev_ = true;
        }
    }

    nlohmann::json SystemMonitor::snapshot()
    {
        std::lock_guard<std::mutex> lock(mu_);

        nlohmann::json out;
        nlohmann::json cpu;
        cpu["cores"] = static_cast<int>(::sysconf(_SC_NPROCESSORS_ONLN));
        cpu["model"] = read_cpu_model();
        double load1 = 0.0, load5 = 0.0, load15 = 0.0;
        read_loadavg(load1, load5, load15);
        cpu["load1"] = load1;
        cpu["load5"] = load5;
        cpu["load15"] = load15;

        uint64_t total = 0, idle = 0;
        double cpu_percent = 0.0;
        if (read_cpu_jiffies(total, idle))
        {
            if (has_prev_ && total > prev_total_)
            {
                const double dtotal = static_cast<double>(total - prev_total_);
                const double didle = static_cast<double>(idle - prev_idle_);
                cpu_percent = std::clamp(100.0 * (1.0 - didle / dtotal), 0.0, 100.0);
            }
            prev_total_ = total;
            prev_idle_ = idle;
            has_prev_ = true;
        }
        cpu["percent"] = cpu_percent;
        out["cpu"] = std::move(cpu);

        nlohmann::json mem;
        double mem_total = 0.0, mem_avail = 0.0;
        if (read_memory(mem_total, mem_avail))
        {
            const double mem_used = std::max(0.0, mem_total - mem_avail);
            mem["total_mb"] = mem_total;
            mem["used_mb"] = mem_used;
            mem["available_mb"] = mem_avail;
            mem["percent"] = mem_total > 0.0 ? std::clamp(100.0 * mem_used / mem_total, 0.0, 100.0) : 0.0;
        }
        out["memory"] = std::move(mem);

        nlohmann::json disk;
        double disk_total = 0.0, disk_used = 0.0, disk_free = 0.0;
        if (read_disk(disk_total, disk_used, disk_free))
        {
            disk["path"] = "/";
            disk["total_mb"] = disk_total;
            disk["used_mb"] = disk_used;
            disk["free_mb"] = disk_free;
            disk["percent"] = disk_total > 0.0 ? std::clamp(100.0 * disk_used / disk_total, 0.0, 100.0) : 0.0;
        }
        out["disk"] = std::move(disk);

        out["hostname"] = host_name();
        struct utsname uts{};
        if (::uname(&uts) == 0)
            out["kernel"] = std::string(uts.sysname) + " " + uts.release;
        return out;
    }

} // namespace lajilao::server
