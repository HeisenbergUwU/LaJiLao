// Qwen4 MTP drafter public interface.
// Dependency: qwen4_mtp.cpp implements this; qwen4_model.cpp consumes it.
#pragma once

// Qwen4-35B-A3B MTP drafter runtime (single GPU, dense attention, sm_75).

#include <cstddef>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <memory>
#include <string>

namespace lajilao::models::qwen4
{
    class MtpRuntime
    {
    public:
        MtpRuntime();
        ~MtpRuntime();
        MtpRuntime(const MtpRuntime &) = delete;
        MtpRuntime &operator=(const MtpRuntime &) = delete;

        void load(const std::string &model_path, const std::string &mtp_dir,
                  const uint8_t *embed_host, size_t embed_bytes, size_t embed_row_bytes,
                  int device, int context, float eps);
        void reset(cudaStream_t stream = nullptr);
        void forward(const float *d_R, const int32_t *d_tok, int pos, int32_t *d_tok_out,
                     cudaStream_t stream);

        int device() const;
        int context() const;
        int32_t *tok_dev();
        int32_t *draft_dev();
        const float *Rm_dev() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lajilao::models::qwen4
