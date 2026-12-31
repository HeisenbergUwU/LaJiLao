// Main CLI dispatcher: Qwen4 is the default backend.
// Dependency: main_cli -> run_qwen4_cli (default) / run_glimmer_cli (explicit).
#include "lajilao/app/cli_backends.hpp"

#include <iostream>
#include <string>
#include <vector>

namespace
{
    int dispatch(int argc, char **argv)
    {
        std::string backend = "qwen4";
        int first_arg = 1;
        std::vector<char *> forwarded;
        forwarded.push_back(argv[0]);

        if (argc > 1)
        {
            const std::string a1 = argv[1];
            if (a1 == "qwen4" || a1 == "glimmer" || a1 == "minicpm_o" ||
                a1 == "cascade3")
            {
                backend = a1;
                first_arg = 2;
            }
            else if (a1 == "--backend")
            {
                if (argc < 3)
                {
                    std::cerr << "error: --backend requires qwen4, glimmer, minicpm_o or "
                                 "cascade3\n";
                    return 2;
                }
                backend = argv[2];
                first_arg = 3;
            }
        }
        for (int i = first_arg; i < argc; ++i)
            forwarded.push_back(argv[i]);

        if (backend == "qwen4")
            return run_qwen4_cli(static_cast<int>(forwarded.size()), forwarded.data());
        if (backend == "glimmer")
            return run_glimmer_cli(static_cast<int>(forwarded.size()), forwarded.data());
        if (backend == "minicpm_o")
            return run_minicpm_o_cli(static_cast<int>(forwarded.size()), forwarded.data());
        if (backend == "cascade3")
            return run_cascade3_cli(static_cast<int>(forwarded.size()), forwarded.data());
        std::cerr << "error: unknown backend '" << backend
                  << "' (expected qwen4, glimmer, minicpm_o or cascade3)\n";
        return 2;
    }
} // namespace

int main(int argc, char **argv) { return dispatch(argc, argv); }
