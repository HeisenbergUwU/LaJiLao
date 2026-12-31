// MiniCPM-o argmax kernels for Turing sm_75.
#include "minicpm_o_device_common.cuh"

namespace lajilao::models::minicpm_o::kernels
{
    namespace
    {
        // ---------------- argmax ----------------
        template <bool WithVal>
        __global__ void __launch_bounds__(1024) argmax_f32_kernel(
            const float *__restrict__ x, int n, int32_t *__restrict__ out_idx,
            float *__restrict__ out_val)
        {
            __shared__ float sv[1024];
            __shared__ int si[1024];
            const int tid = static_cast<int>(threadIdx.x);
            float best = -INFINITY;
            int besti = 0x7fffffff;
            const int n4 = n & ~3;
            const int tid4 = tid * 4;
            for (int i = tid4; i < n4; i += 4096)
            {
                const float4 v4 = *reinterpret_cast<const float4 *>(x + i);
                const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int idx = i + j;
                    if (vv[j] > best || (vv[j] == best && idx < besti))
                    {
                        best = vv[j];
                        besti = idx;
                    }
                }
            }
            for (int i = n4 + tid; i < n; i += 1024)
            {
                const float v = x[i];
                if (v > best || (v == best && i < besti))
                {
                    best = v;
                    besti = i;
                }
            }
            sv[tid] = best;
            si[tid] = besti;
            __syncthreads();
            for (int stride = 512; stride > 0; stride >>= 1)
            {
                if (tid < stride)
                {
                    const float a = sv[tid], b = sv[tid + stride];
                    const int ia = si[tid], ib = si[tid + stride];
                    if (b > a || (b == a && ib < ia))
                    {
                        sv[tid] = b;
                        si[tid] = ib;
                    }
                }
                __syncthreads();
            }
            if (tid == 0)
            {
                out_idx[0] = si[0];
                if constexpr (WithVal)
                    out_val[0] = sv[0];
            }
        }

    } // namespace

    void argmax_f32(const float *x, int n, int32_t *out_idx, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "argmax_f32");
        argmax_f32_kernel<false><<<1, 1024, 0, stream>>>(x, n, out_idx, nullptr);
        COMMON_CUDA_CHECK(cudaGetLastError(), "argmax_f32 launch", device);
    }

    void argmax_f32_val(const float *x, int n, int32_t *out_idx, float *out_val, int device,
                        cudaStream_t stream)
    {
        DeviceGuard guard(device, "argmax_f32_val");
        argmax_f32_kernel<true><<<1, 1024, 0, stream>>>(x, n, out_idx, out_val);
        COMMON_CUDA_CHECK(cudaGetLastError(), "argmax_f32_val launch", device);
    }

} // namespace lajilao::models::minicpm_o::kernels
