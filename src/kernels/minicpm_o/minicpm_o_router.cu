// MiniCPM-o router GEMV + top-k kernel for Turing sm_75.
#include "minicpm_o_device_common.cuh"

namespace lajilao::models::minicpm_o::kernels
{
    namespace
    {
        // Shared grid-completion, softmax and top-k selection helpers used by the
        // fused router kernels below.
        __device__ __forceinline__ bool grid_completion_last(int32_t *counter)
        {
            __threadfence();
            __syncthreads();
            __shared__ int is_last;
            if (threadIdx.x == 0)
            {
                const int done = atomicAdd(counter, 1) + 1;
                is_last = (done == static_cast<int>(gridDim.x));
                if (is_last)
                    *counter = 0;
            }
            __syncthreads();
            return is_last != 0;
        }

        __device__ __forceinline__ void block_softmax256(float lg, float *sp, float *red, int tid,
                                                         int lane, int warp)
        {
            const float mx = warp_max(lg);
            if (lane == 0)
                red[warp] = mx;
            __syncthreads();
            if (tid == 0)
            {
                float m = red[0];
                for (int i = 1; i < 8; ++i)
                    m = fmaxf(m, red[i]);
                red[0] = m;
            }
            __syncthreads();
            const float ex = expf(lg - red[0]);
            const float sm = warp_sum(ex);
            if (lane == 0)
                red[warp] = sm;
            __syncthreads();
            if (tid == 0)
            {
                float s = 0.0f;
                for (int i = 0; i < 8; ++i)
                    s += red[i];
                red[0] = s;
            }
            __syncthreads();
            sp[tid] = ex / red[0];
            __syncthreads();
        }

        __device__ __forceinline__ void warp_topk8_lane(float *sp, int lane, float (&selw)[8],
                                                        int (&ids)[8])
        {
            for (int k = 0; k < 8; ++k)
            {
                float bp = -INFINITY;
                int bi = 0x7fffffff;
                for (int j = 0; j < 8; ++j)
                {
                    const int id = lane * 8 + j;
                    const float p = sp[id];
                    if (p > bp)
                    {
                        bp = p;
                        bi = id;
                    }
                }
                for (int off = 16; off > 0; off >>= 1)
                {
                    const float op = __shfl_xor_sync(0xffffffffu, bp, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (op > bp || (op == bp && oi < bi))
                    {
                        bp = op;
                        bi = oi;
                    }
                }
                selw[k] = bp;
                ids[k] = bi;
                if (bi >= lane * 8 && bi < lane * 8 + 8)
                    sp[bi] = -INFINITY;
                __syncwarp();
            }
        }

        __device__ __forceinline__ void topk8_softmax_store(const float (&selw)[8],
                                                            const int (&ids)[8], int lane,
                                                            int32_t *ids_out, float *w_out)
        {
            if (lane != 0)
                return;
            float sum = 0.0f;
            for (int k = 0; k < 8; ++k)
                sum += selw[k];
            sum = fmaxf(sum, 6.103515625e-5f);
            for (int k = 0; k < 8; ++k)
            {
                ids_out[k] = ids[k];
                w_out[k] = selw[k] / sum;
            }
        }

        __device__ __forceinline__ void topk8_logit_store(const float (&selw)[8],
                                                          const int (&ids)[8], int lane,
                                                          int32_t *ids_out, float *w_out)
        {
            float ex = 0.0f;
            if (lane < 8)
                ex = expf(selw[lane] - selw[0]);
            float sum = ex;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, off, 8);
            sum = __shfl_sync(0xffffffffu, sum, 0);
            if (lane < 8)
            {
                ids_out[lane] = ids[lane];
                w_out[lane] = ex / fmaxf(sum, 6.103515625e-5f);
            }
        }

        // Fused router projection (F32 GEMV, float4) + top-k softmax + shared gate.
        // grid = ceil(N/8) blocks x 256 threads; last block runs the 256-way top-k.
        __global__ void router_gemv_topk_kernel(const float *__restrict__ w,
                                                const float *__restrict__ x,
                                                float *__restrict__ logits, int K, int N,
                                                int32_t *__restrict__ ids_out,
                                                float *__restrict__ w_out,
                                                float *__restrict__ sg_out,
                                                int32_t *__restrict__ counter)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row < N)
            {
                const float *wrow = w + static_cast<size_t>(row) * K;
                float acc = 0.0f;
#pragma unroll
                for (int k = lane * 4; k < K; k += 128)
                {
                    const float4 wv = *reinterpret_cast<const float4 *>(wrow + k);
                    const float4 xv = *reinterpret_cast<const float4 *>(x + k);
                    acc = fmaf(wv.x, xv.x, acc);
                    acc = fmaf(wv.y, xv.y, acc);
                    acc = fmaf(wv.z, xv.z, acc);
                    acc = fmaf(wv.w, xv.w, acc);
                }
                acc = warp_sum(acc);
                if (lane == 0)
                    logits[row] = acc;
            }
            if (!grid_completion_last(counter))
                return;
            __shared__ float sp[256];
            __shared__ float red[8];
            block_softmax256(logits[tid], sp, red, tid, lane, warp);
            if (tid == 0)
                *sg_out = sigmoidf_dev(logits[256]);
            if (warp == 0)
            {
                float selw[8];
                int ids[8];
                warp_topk8_lane(sp, lane, selw, ids);
                topk8_softmax_store(selw, ids, lane, ids_out, w_out);
            }
        }

    } // namespace

    void router_gemv_topk(const float *w, const float *x, float *logits, int K, int N,
                          int32_t *ids_out, float *w_out, float *sg_out, int32_t *counter,
                          int device, cudaStream_t stream)
    {
        if (K <= 0 || (K % 4) != 0 || N != 256 + 1)
            throw std::invalid_argument("router_gemv_topk: invalid shape");
        DeviceGuard guard(device, "router_gemv_topk");
        const unsigned grid = static_cast<unsigned>((N + 7) / 8);
        router_gemv_topk_kernel<<<grid, 256, 0, stream>>>(w, x, logits, K, N, ids_out, w_out,
                                                         sg_out, counter);
        COMMON_CUDA_CHECK(cudaGetLastError(), "router_gemv_topk launch", device);
    }

} // namespace lajilao::models::minicpm_o::kernels
