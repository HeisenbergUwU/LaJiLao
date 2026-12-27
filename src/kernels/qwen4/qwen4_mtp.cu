// Qwen4-35B-A3B MTP drafter operator kernels for Turing sm_75.
#include "qwen4_mtp_device.cuh"

namespace lajilao::models::qwen4::kernels
{
    namespace
    {
        constexpr float kFwhtNorm128 = 0.08838834764831845f; // 1/sqrt(128)
        constexpr int kMtpExperts = 256;
        constexpr int kMtpExpStride = 3342336; // 512*2048 + 512*2048 + 2048*512 packed Q8_0
        constexpr int kMtpExpGateQ = 0;
        constexpr int kMtpExpGateD = 512 * 2048;
        constexpr int kMtpExpUpQ = kMtpExpGateD + 512 * (2048 / 32) * 2;
        constexpr int kMtpExpUpD = kMtpExpUpQ + 512 * 2048;
        constexpr int kMtpExpDownQ = kMtpExpUpD + 512 * (2048 / 32) * 2;
        constexpr int kMtpExpDownD = kMtpExpDownQ + 2048 * 512;
        static_assert(kMtpExpDownD + 2048 * (512 / 32) * 2 == kMtpExpStride, "MTP expert stride");

        __device__ __constant__ int8_t kIq4TableDev[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10,
            1, 13, 25, 38, 53, 69, 89, 113};

        __global__ void fwht128_rows_kernel(const float *__restrict__ x,
                                            float *__restrict__ y, int nblocks)
        {
            __shared__ float a[128];
            __shared__ float b[128];
            const int blk = static_cast<int>(blockIdx.x);
            if (blk >= nblocks)
                return;
            const int tid = static_cast<int>(threadIdx.x);
            const float *src = x + static_cast<size_t>(blk) * 128u;
            a[tid] = src[tid];
            __syncthreads();
            for (int h = 1; h < 128; h <<= 1)
            {
                const int base = tid & ~((h << 1) - 1);
                const int off = tid - base;
                if (off < h)
                {
                    const float u = a[base + off];
                    const float v = a[base + off + h];
                    b[base + off] = u + v;
                    b[base + off + h] = u - v;
                }
                __syncthreads();
                a[tid] = b[tid];
                __syncthreads();
            }
            y[static_cast<size_t>(blk) * 128u + tid] = a[tid] * kFwhtNorm128;
        }

        __global__ void rmsnorm_f32_kernel(const float *__restrict__ x,
                                           const float *__restrict__ w,
                                           float *__restrict__ y, int dim, float eps)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            float ss = 0.0f;
            for (int i = tid; i < dim; i += static_cast<int>(blockDim.x))
                ss = fmaf(x[i], x[i], ss);
            ss = warp_sum(ss);
            __shared__ float red[8];
            if (lane == 0)
                red[warp] = ss;
            __syncthreads();
            __shared__ float inv;
            if (tid == 0)
            {
                float total = 0.0f;
                const int nw = static_cast<int>(blockDim.x) >> 5;
                for (int i = 0; i < nw; ++i)
                    total += red[i];
                inv = rsqrtf(total / static_cast<float>(dim) + eps);
            }
            __syncthreads();
            const float iv = inv;
            for (int i = tid; i < dim; i += static_cast<int>(blockDim.x))
                y[i] = x[i] * iv * w[i];
        }

        __global__ void add_bcast4_kernel(const float *__restrict__ h2,
                                          const float *__restrict__ e2,
                                          float *__restrict__ out, int hc, int dim)
        {
            const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                          static_cast<int>(threadIdx.x);
            if (d >= dim)
                return;
            const int c = static_cast<int>(blockIdx.y);
            out[static_cast<size_t>(c) * dim + d] =
                h2[static_cast<size_t>(c) * dim + d] + e2[d];
        }

        __global__ void embed_iq4_dequant_kernel(const uint8_t *__restrict__ table,
                                                 size_t row_bytes,
                                                 const int32_t *__restrict__ tok_dev,
                                                 float *__restrict__ out, int dim)
        {
            const int tok = tok_dev[0];
            const uint8_t *row = table + static_cast<size_t>(tok) * row_bytes;
            for (int i = static_cast<int>(threadIdx.x); i < dim;
                 i += static_cast<int>(blockDim.x))
            {
                const int b = i >> 5;
                const int j = i & 31;
                const uint8_t *blk = row + static_cast<size_t>(b) * 18u;
                const uint16_t dbits = *reinterpret_cast<const uint16_t *>(blk);
                const uint8_t q = blk[2 + (j & 15)];
                const int nib = (j < 16) ? (q & 15) : (q >> 4);
                out[i] = half_bits_to_float(dbits) *
                         static_cast<float>(kIq4TableDev[nib]);
            }
        }

        // Gate+up for all top-8 MTP experts. gu is [8][1024] (gate 0..511, up 512..1023).
        __global__ void mtp_moe_gate_up_kernel(const uint8_t *__restrict__ experts,
                                               const int32_t *__restrict__ ids,
                                               const int8_t *__restrict__ xq,
                                               const uint16_t *__restrict__ xd,
                                               float *__restrict__ gu)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            const int topk = static_cast<int>(blockIdx.y);
            if (row >= 512)
                return;
            const int eid = ids[topk];
            const uint8_t *base =
                experts + static_cast<size_t>(eid) * static_cast<size_t>(kMtpExpStride);
            const int8_t *gq = reinterpret_cast<const int8_t *>(base + kMtpExpGateQ) +
                               static_cast<size_t>(row) * 2048u;
            const uint16_t *gd = reinterpret_cast<const uint16_t *>(base + kMtpExpGateD) +
                                 static_cast<size_t>(row) * 64u;
            const int8_t *uq = reinterpret_cast<const int8_t *>(base + kMtpExpUpQ) +
                               static_cast<size_t>(row) * 2048u;
            const uint16_t *ud = reinterpret_cast<const uint16_t *>(base + kMtpExpUpD) +
                                 static_cast<size_t>(row) * 64u;
            const float g = dot_q8p_k2048(gq, gd, xq, xd, lane);
            const float u = dot_q8p_k2048(uq, ud, xq, xd, lane);
            if (lane == 0)
            {
                float *gout = gu + static_cast<size_t>(topk) * 1024u;
                gout[row] = g;
                gout[512 + row] = u;
            }
        }

        // Down projection over top-8 experts + weighted sum + shared expert gate.
        __global__ void mtp_moe_down_combine_kernel(
            const uint8_t *__restrict__ experts, const int32_t *__restrict__ ids,
            const float *__restrict__ weights, const int8_t *__restrict__ act_q,
            const uint16_t *__restrict__ act_d, const float *__restrict__ sg,
            const float *__restrict__ shared_out, float *__restrict__ y)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int row = static_cast<int>(blockIdx.x) * 8 + warp;
            if (row >= 2048)
                return;
            float sum = 0.0f;
            for (int topk = 0; topk < 8; ++topk)
            {
                const int eid = ids[topk];
                const uint8_t *base =
                    experts + static_cast<size_t>(eid) * static_cast<size_t>(kMtpExpStride);
                const int8_t *dq = reinterpret_cast<const int8_t *>(base + kMtpExpDownQ) +
                                   static_cast<size_t>(row) * 512u;
                const uint16_t *dd = reinterpret_cast<const uint16_t *>(base + kMtpExpDownD) +
                                     static_cast<size_t>(row) * 16u;
                const int8_t *aq = act_q + static_cast<size_t>(topk) * 512u;
                const uint16_t *ad = act_d + static_cast<size_t>(topk) * 16u;
                const float d = dot_q8p_k512(dq, dd, aq, ad, lane);
                if (lane == 0)
                    sum = fmaf(weights[topk], d, sum);
            }
            if (lane == 0)
                y[row] = sum + sg[0] * shared_out[row];
        }

        __global__ void argmax_f32_rows_kernel(const float *__restrict__ x, int rows, int n,
                                               int32_t *__restrict__ out_idx,
                                               float *__restrict__ out_val)
        {
            const int row = static_cast<int>(blockIdx.x);
            if (row >= rows)
                return;
            const float *xr = x + static_cast<size_t>(row) * static_cast<size_t>(n);
            const int tid = static_cast<int>(threadIdx.x);
            float best = -INFINITY;
            int besti = 0x7fffffff;
            for (int i = tid; i < n; i += static_cast<int>(blockDim.x))
            {
                const float v = xr[i];
                if (v > best || (v == best && i < besti))
                {
                    best = v;
                    besti = i;
                }
            }
            __shared__ float sv[256];
            __shared__ int si[256];
            sv[tid] = best;
            si[tid] = besti;
            __syncthreads();
            for (int stride = 128; stride > 0; stride >>= 1)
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
                out_idx[row] = si[0];
                out_val[row] = sv[0];
            }
        }

    } // namespace

    void fwht128_rows(const float *x, float *y, int rows, int dim, int device,
                      cudaStream_t stream)
    {
        if (rows <= 0 || dim <= 0 || (dim % 128) != 0)
            throw std::invalid_argument("fwht128_rows: invalid shape");
        DeviceGuard guard(device, "fwht128_rows");
        const int nblocks = rows * (dim / 128);
        fwht128_rows_kernel<<<nblocks, 128, 0, stream>>>(x, y, nblocks);
        QWEN4_CHECK(cudaGetLastError(), "fwht128_rows launch", device);
    }

    void rmsnorm_f32(const float *x, const float *w, float *y, int dim, float eps, int device,
                     cudaStream_t stream)
    {
        if (dim <= 0 || (dim % 32) != 0 || dim > 8192)
            throw std::invalid_argument("rmsnorm_f32: invalid shape");
        DeviceGuard guard(device, "rmsnorm_f32");
        rmsnorm_f32_kernel<<<1, 256, 0, stream>>>(x, w, y, dim, eps);
        QWEN4_CHECK(cudaGetLastError(), "rmsnorm_f32 launch", device);
    }

    void mtp_add_bcast4(const float *h2, const float *e2, float *out, int hc, int dim,
                        int device, cudaStream_t stream)
    {
        if (hc <= 0 || dim <= 0)
            throw std::invalid_argument("mtp_add_bcast4: invalid shape");
        DeviceGuard guard(device, "mtp_add_bcast4");
        const dim3 grid(static_cast<unsigned>((dim + 255) / 256), static_cast<unsigned>(hc));
        add_bcast4_kernel<<<grid, 256, 0, stream>>>(h2, e2, out, hc, dim);
        QWEN4_CHECK(cudaGetLastError(), "mtp_add_bcast4 launch", device);
    }

    void embed_iq4_dequant(const uint8_t *table, size_t row_bytes, const int32_t *tok_dev,
                           float *out, int dim, int device, cudaStream_t stream)
    {
        if (dim <= 0 || (dim % 32) != 0 || row_bytes == 0)
            throw std::invalid_argument("embed_iq4_dequant: invalid shape");
        DeviceGuard guard(device, "embed_iq4_dequant");
        embed_iq4_dequant_kernel<<<1, 256, 0, stream>>>(table, row_bytes, tok_dev, out, dim);
        QWEN4_CHECK(cudaGetLastError(), "embed_iq4_dequant launch", device);
    }

    void mtp_moe_gate_up(const void *experts, const int32_t *ids, const int8_t *xq,
                         const uint16_t *xd, float *gu, int device, cudaStream_t stream)
    {
        DeviceGuard guard(device, "mtp_moe_gate_up");
        const dim3 grid(64, 8);
        mtp_moe_gate_up_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t *>(experts), ids, xq, xd, gu);
        QWEN4_CHECK(cudaGetLastError(), "mtp_moe_gate_up launch", device);
    }

    void mtp_moe_down_combine(const void *experts, const int32_t *ids, const float *weights,
                              const int8_t *act_q, const uint16_t *act_d, const float *sg,
                              const float *shared_out, float *y, int device,
                              cudaStream_t stream)
    {
        DeviceGuard guard(device, "mtp_moe_down_combine");
        mtp_moe_down_combine_kernel<<<256, 256, 0, stream>>>(
            static_cast<const uint8_t *>(experts), ids, weights, act_q, act_d, sg,
            shared_out, y);
        QWEN4_CHECK(cudaGetLastError(), "mtp_moe_down_combine launch", device);
    }

    void argmax_f32_rows(const float *x, int rows, int n, int32_t *out_idx, float *out_val,
                         int device, cudaStream_t stream)
    {
        if (rows <= 0 || n <= 0)
            throw std::invalid_argument("argmax_f32_rows: invalid shape");
        DeviceGuard guard(device, "argmax_f32_rows");
        argmax_f32_rows_kernel<<<rows, 256, 0, stream>>>(x, rows, n, out_idx, out_val);
        QWEN4_CHECK(cudaGetLastError(), "argmax_f32_rows launch", device);
    }

} // namespace lajilao::models::qwen4::kernels
