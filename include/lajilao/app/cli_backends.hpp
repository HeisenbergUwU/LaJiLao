#pragma once

// Plain entry points for the two model CLIs. `lajilao` dispatches to
// run_qwen4_cli by default; `lajilao --backend glimmer` selects Glimmer.
int run_qwen4_cli(int argc, char **argv);
int run_glimmer_cli(int argc, char **argv);
int run_minicpm_o_cli(int argc, char **argv);
int run_minicpm_o_duplex_cli(int argc, char **argv);
int run_cascade3_cli(int argc, char **argv);
