#include "strata/core/tp_comm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {
namespace {

__device__ __forceinline__ float4 load_cv_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ void store_wt_f4(float4* p, float4 v) {
    asm volatile("st.global.wt.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint4 load_cv_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ void store_wt_u4(uint4* p, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__global__ void tp_allreduce_kernel(float* __restrict__ local_buf,
                                    float* __restrict__ my_map_base,
                                    const float* __restrict__ peer_map_base,
                                    volatile uint32_t* __restrict__ my_flag,
                                    volatile uint32_t* __restrict__ peer_flag,
                                    int n_elems,
                                    size_t slot_floats,
                                    uint32_t step) {
    const int tid = threadIdx.x;
    const size_t slot_off = (size_t) (step & (TpComm::kRingSlots - 1u)) * slot_floats;
    float* my_map = my_map_base + slot_off;
    const float* peer_map = peer_map_base + slot_off;

    const int n4 = n_elems >> 2;
    float4* l4 = reinterpret_cast<float4*>(local_buf);
    float4* m4 = reinterpret_cast<float4*>(my_map);
    const float4* p4 = reinterpret_cast<const float4*>(peer_map);
    for (int i = tid; i < n4; i += blockDim.x) {
        store_wt_f4(m4 + i, l4[i]);
    }
    for (int i = (n4 << 2) + tid; i < n_elems; i += blockDim.x) {
        *(volatile float*) (my_map + i) = local_buf[i];
    }
    __syncthreads();
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(my_flag), "r"(step) : "memory");
        uint32_t pf = 0;
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(peer_flag) : "memory");
            if (pf >= step) break;
        }
#elif defined(__CUDA_ARCH__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        __threadfence_system();
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(my_flag), "r"(step) : "memory");
        uint32_t pf = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(peer_flag) : "memory");
        } while (pf < step);
#else
        *my_flag = step;
        __threadfence_system();
        while (*peer_flag < step) {
        }
        __threadfence_system();
#endif
    }
    __syncthreads();
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 a = l4[i];
        const float4 b = load_cv_f4(p4 + i);
        l4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    for (int i = (n4 << 2) + tid; i < n_elems; i += blockDim.x) {
        local_buf[i] += *(const volatile float*) (peer_map + i);
    }
}

// P2: Register-cached + MLP-pipelined BF16 AllReduce (100% bitwise identical to tp_allreduce_bf16_kernel).
// Eliminates the redundant post-barrier VRAM reload of local_buf AND issues all K peer PCIe reads
// back-to-back in flight concurrently (hiding PCIe round-trip latency for T=4..16 windows).
template <int K>
__global__ void __launch_bounds__(1024, 1)
tp_allreduce_bf16_reg_kernel(float* __restrict__ local_buf,
                             float* __restrict__ my_map_base,
                             const float* __restrict__ peer_map_base,
                             volatile uint32_t* __restrict__ my_flag,
                             volatile uint32_t* __restrict__ peer_flag,
                             int n_elems,
                             size_t slot_floats,
                             uint32_t step) {
    const int tid = threadIdx.x;
    const size_t slot_off = (size_t) (step & (TpComm::kRingSlots - 1u)) * slot_floats;
    float* my_map = my_map_base + slot_off;
    const float* peer_map = peer_map_base + slot_off;

    const int n8 = n_elems >> 3;
    float4* l4 = reinterpret_cast<float4*>(local_buf);
    uint4* m4 = reinterpret_cast<uint4*>(my_map);
    const uint4* p4 = reinterpret_cast<const uint4*>(peer_map);

    float4 ra[K], rb[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * 1024;
        if (i < n8) {
            const float4 a = l4[2 * i];
            const float4 b = l4[2 * i + 1];
            ra[k] = a;
            rb[k] = b;
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(b.x, b.y);
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(b.z, b.w);
            uint4 v;
            std::memcpy(&v.x, &p0, 4);
            std::memcpy(&v.y, &p1, 4);
            std::memcpy(&v.z, &p2, 4);
            std::memcpy(&v.w, &p3, 4);
            store_wt_u4(m4 + i, v);
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(my_flag), "r"(step) : "memory");
        uint32_t pf = 0;
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(peer_flag) : "memory");
            if (pf >= step) break;
        }
#elif defined(__CUDA_ARCH__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        __threadfence_system();
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(my_flag), "r"(step) : "memory");
        uint32_t pf = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(peer_flag) : "memory");
        } while (pf < step);
#else
        *my_flag = step;
        __threadfence_system();
        while (*peer_flag < step) {
        }
        __threadfence_system();
#endif
    }
    __syncthreads();
    uint4 pv[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * 1024;
        if (i < n8) pv[k] = load_cv_u4(p4 + i);
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * 1024;
        if (i < n8) {
            const uint4 v = pv[k];
            __nv_bfloat162 p0, p1, p2, p3;
            std::memcpy(&p0, &v.x, 4);
            std::memcpy(&p1, &v.y, 4);
            std::memcpy(&p2, &v.z, 4);
            std::memcpy(&p3, &v.w, 4);
            const float2 f0 = __bfloat1622float2(p0);
            const float2 f1 = __bfloat1622float2(p1);
            const float2 f2 = __bfloat1622float2(p2);
            const float2 f3 = __bfloat1622float2(p3);
            float4 a = ra[k];
            float4 b = rb[k];
            a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
            b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            l4[2 * i] = a;
            l4[2 * i + 1] = b;
        }
    }
}

__global__ void tp_allreduce_bf16_kernel(float* __restrict__ local_buf,
                                         float* __restrict__ my_map_base,
                                         const float* __restrict__ peer_map_base,
                                         volatile uint32_t* __restrict__ my_flag,
                                         volatile uint32_t* __restrict__ peer_flag,
                                         int n_elems,
                                         size_t slot_floats,
                                         uint32_t step) {
    const int tid = threadIdx.x;
    const size_t slot_off = (size_t) (step & (TpComm::kRingSlots - 1u)) * slot_floats;
    float* my_map = my_map_base + slot_off;
    const float* peer_map = peer_map_base + slot_off;

    const int n8 = n_elems >> 3;
    float4* l4 = reinterpret_cast<float4*>(local_buf);
    uint4* m4 = reinterpret_cast<uint4*>(my_map);
    const uint4* p4 = reinterpret_cast<const uint4*>(peer_map);
    for (int i = tid; i < n8; i += blockDim.x) {
        const float4 a = l4[2 * i];
        const float4 b = l4[2 * i + 1];
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 p2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 p3 = __floats2bfloat162_rn(b.z, b.w);
        uint4 v;
        std::memcpy(&v.x, &p0, 4);
        std::memcpy(&v.y, &p1, 4);
        std::memcpy(&v.z, &p2, 4);
        std::memcpy(&v.w, &p3, 4);
        store_wt_u4(m4 + i, v);
    }
    __syncthreads();
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(my_flag), "r"(step) : "memory");
        uint32_t pf = 0;
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(peer_flag) : "memory");
            if (pf >= step) break;
        }
#elif defined(__CUDA_ARCH__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        __threadfence_system();
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(my_flag), "r"(step) : "memory");
        uint32_t pf = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(peer_flag) : "memory");
        } while (pf < step);
#else
        *my_flag = step;
        __threadfence_system();
        while (*peer_flag < step) {
        }
        __threadfence_system();
#endif
    }
    __syncthreads();
    for (int i = tid; i < n8; i += blockDim.x) {
        float4 a = l4[2 * i];
        float4 b = l4[2 * i + 1];
        const uint4 v = load_cv_u4(p4 + i);
        __nv_bfloat162 p0, p1, p2, p3;
        std::memcpy(&p0, &v.x, 4);
        std::memcpy(&p1, &v.y, 4);
        std::memcpy(&p2, &v.z, 4);
        std::memcpy(&p3, &v.w, 4);
        const float2 f0 = __bfloat1622float2(p0);
        const float2 f1 = __bfloat1622float2(p1);
        const float2 f2 = __bfloat1622float2(p2);
        const float2 f3 = __bfloat1622float2(p3);
        a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
        b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
        l4[2 * i] = a;
        l4[2 * i + 1] = b;
    }
}

// P2-FP16: Register-cached + MLP-pipelined FP16 AllReduce (hardware __half2 on Turing sm_75 & Ampere+ sm_80+).
// Eliminates redundant post-barrier VRAM reload of local_buf AND pipelines K concurrent peer reads (NVLink or PCIe).
template <int K>
__global__ void __launch_bounds__(1024, 1)
tp_allreduce_fp16_reg_kernel(float* __restrict__ local_buf,
                             float* __restrict__ my_map_base,
                             const float* __restrict__ peer_map_base,
                             volatile uint32_t* __restrict__ my_flag,
                             volatile uint32_t* __restrict__ peer_flag,
                             int n_elems,
                             size_t slot_floats,
                             uint32_t step) {
    const int tid = threadIdx.x;
    const size_t slot_off = (size_t) (step & (TpComm::kRingSlots - 1u)) * slot_floats;
    float* my_map = my_map_base + slot_off;
    const float* peer_map = peer_map_base + slot_off;

    const int n8 = n_elems >> 3;
    float4* l4 = reinterpret_cast<float4*>(local_buf);
    uint4* m4 = reinterpret_cast<uint4*>(my_map);
    const uint4* p4 = reinterpret_cast<const uint4*>(peer_map);

    float4 ra[K], rb[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * 1024;
        if (i < n8) {
            const float4 a = l4[2 * i];
            const float4 b = l4[2 * i + 1];
            ra[k] = a;
            rb[k] = b;
            const __half2 p0 = __floats2half2_rn(a.x, a.y);
            const __half2 p1 = __floats2half2_rn(a.z, a.w);
            const __half2 p2 = __floats2half2_rn(b.x, b.y);
            const __half2 p3 = __floats2half2_rn(b.z, b.w);
            uint4 v;
            std::memcpy(&v.x, &p0, 4);
            std::memcpy(&v.y, &p1, 4);
            std::memcpy(&v.z, &p2, 4);
            std::memcpy(&v.w, &p3, 4);
            store_wt_u4(m4 + i, v);
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(my_flag), "r"(step) : "memory");
        uint32_t pf = 0;
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(peer_flag) : "memory");
            if (pf >= step) break;
        }
#else
        *my_flag = step;
        __threadfence_system();
        while (*peer_flag < step) {}
        __threadfence_system();
#endif
    }
    __syncthreads();
    uint4 pv[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * 1024;
        if (i < n8) pv[k] = load_cv_u4(p4 + i);
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = tid + k * 1024;
        if (i < n8) {
            const uint4 v = pv[k];
            __half2 p0, p1, p2, p3;
            std::memcpy(&p0, &v.x, 4);
            std::memcpy(&p1, &v.y, 4);
            std::memcpy(&p2, &v.z, 4);
            std::memcpy(&p3, &v.w, 4);
            const float2 f0 = __half22float2(p0);
            const float2 f1 = __half22float2(p1);
            const float2 f2 = __half22float2(p2);
            const float2 f3 = __half22float2(p3);
            float4 a = ra[k];
            float4 b = rb[k];
            a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
            b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            l4[2 * i] = a;
            l4[2 * i + 1] = b;
        }
    }
}

__global__ void tp_allreduce_fp16_kernel(float* __restrict__ local_buf,
                                         float* __restrict__ my_map_base,
                                         const float* __restrict__ peer_map_base,
                                         volatile uint32_t* __restrict__ my_flag,
                                         volatile uint32_t* __restrict__ peer_flag,
                                         int n_elems,
                                         size_t slot_floats,
                                         uint32_t step) {
    const int tid = threadIdx.x;
    const size_t slot_off = (size_t) (step & (TpComm::kRingSlots - 1u)) * slot_floats;
    float* my_map = my_map_base + slot_off;
    const float* peer_map = peer_map_base + slot_off;

    const int n8 = n_elems >> 3;
    float4* l4 = reinterpret_cast<float4*>(local_buf);
    uint4* m4 = reinterpret_cast<uint4*>(my_map);
    const uint4* p4 = reinterpret_cast<const uint4*>(peer_map);
    for (int i = tid; i < n8; i += blockDim.x) {
        const float4 a = l4[2 * i];
        const float4 b = l4[2 * i + 1];
        const __half2 p0 = __floats2half2_rn(a.x, a.y);
        const __half2 p1 = __floats2half2_rn(a.z, a.w);
        const __half2 p2 = __floats2half2_rn(b.x, b.y);
        const __half2 p3 = __floats2half2_rn(b.z, b.w);
        uint4 v;
        std::memcpy(&v.x, &p0, 4);
        std::memcpy(&v.y, &p1, 4);
        std::memcpy(&v.z, &p2, 4);
        std::memcpy(&v.w, &p3, 4);
        store_wt_u4(m4 + i, v);
    }
    __syncthreads();
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(my_flag), "r"(step) : "memory");
        uint32_t pf = 0;
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(peer_flag) : "memory");
            if (pf >= step) break;
        }
#elif defined(__CUDA_ARCH__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        __threadfence_system();
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(my_flag), "r"(step) : "memory");
        uint32_t pf = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(peer_flag) : "memory");
        } while (pf < step);
#else
        *my_flag = step;
        __threadfence_system();
        while (*peer_flag < step) {
        }
        __threadfence_system();
#endif
    }
    __syncthreads();
    for (int i = tid; i < n8; i += blockDim.x) {
        float4 a = l4[2 * i];
        float4 b = l4[2 * i + 1];
        const uint4 v = load_cv_u4(p4 + i);
        __half2 p0, p1, p2, p3;
        std::memcpy(&p0, &v.x, 4);
        std::memcpy(&p1, &v.y, 4);
        std::memcpy(&p2, &v.z, 4);
        std::memcpy(&p3, &v.w, 4);
        const float2 f0 = __half22float2(p0);
        const float2 f1 = __half22float2(p1);
        const float2 f2 = __half22float2(p2);
        const float2 f3 = __half22float2(p3);
        a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
        b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
        l4[2 * i] = a;
        l4[2 * i + 1] = b;
    }
}

__global__ void tp_push_kernel(const float* __restrict__ local_buf,
                               float* __restrict__ my_map,
                               int64_t n_elems) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n4 = n_elems >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(local_buf);
    float4* m4 = reinterpret_cast<float4*>(my_map);
    for (int64_t i = tid; i < n4; i += stride) {
        store_wt_f4(m4 + i, l4[i]);
    }
    for (int64_t i = (n4 << 2) + tid; i < n_elems; i += stride) {
        *(volatile float*) (my_map + i) = local_buf[i];
    }
    if (threadIdx.x == 0) __threadfence_system();
}

__global__ void tp_barrier_kernel(volatile uint32_t* __restrict__ my_flag,
                                  volatile uint32_t* __restrict__ peer_flag,
                                  uint32_t step) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(my_flag), "r"(step) : "memory");
    uint32_t pf = 0;
    for (;;) {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(peer_flag) : "memory");
        if (pf >= step) break;
        __nanosleep(20);
    }
#else
    __threadfence_system();
    *my_flag = step;
    __threadfence_system();
    while (*peer_flag < step) {}
    __threadfence_system();
#endif
}

__global__ void tp_pull_kernel(float* __restrict__ local_buf,
                               const float* __restrict__ peer_map,
                               int64_t n_elems) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n4 = n_elems >> 2;
    float4* l4 = reinterpret_cast<float4*>(local_buf);
    const float4* p4 = reinterpret_cast<const float4*>(peer_map);
    for (int64_t i = tid; i < n4; i += stride) {
        const float4 a = l4[i];
        const float4 b = load_cv_f4(p4 + i);
        l4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    for (int64_t i = (n4 << 2) + tid; i < n_elems; i += stride) {
        local_buf[i] += *(const volatile float*) (peer_map + i);
    }
}

__global__ void tp_pack_bf16_kernel(const float* __restrict__ src,
                                    __nv_bfloat16* __restrict__ dst,
                                    int64_t n_elems) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n8 = n_elems >> 3;
    const float4* l4 = reinterpret_cast<const float4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = tid; i < n8; i += stride) {
        const float4 a = l4[2 * i];
        const float4 b = l4[2 * i + 1];
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 p2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 p3 = __floats2bfloat162_rn(b.z, b.w);
        uint4 v;
        std::memcpy(&v.x, &p0, 4);
        std::memcpy(&v.y, &p1, 4);
        std::memcpy(&v.z, &p2, 4);
        std::memcpy(&v.w, &p3, 4);
        d4[i] = v;
    }
    for (int64_t i = (n8 << 3) + tid; i < n_elems; i += stride) {
        dst[i] = __float2bfloat16(src[i]);
    }
}

__global__ void tp_unpack_add_bf16_kernel(float* __restrict__ dst,
                                          const __nv_bfloat16* __restrict__ peer_dev,
                                          int64_t n_elems) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n8 = n_elems >> 3;
    float4* l4 = reinterpret_cast<float4*>(dst);
    const uint4* p4 = reinterpret_cast<const uint4*>(peer_dev);
    for (int64_t i = tid; i < n8; i += stride) {
        float4 a = l4[2 * i];
        float4 b = l4[2 * i + 1];
        const uint4 v = load_cv_u4(p4 + i);
        __nv_bfloat162 p0, p1, p2, p3;
        std::memcpy(&p0, &v.x, 4);
        std::memcpy(&p1, &v.y, 4);
        std::memcpy(&p2, &v.z, 4);
        std::memcpy(&p3, &v.w, 4);
        const float2 f0 = __bfloat1622float2(p0);
        const float2 f1 = __bfloat1622float2(p1);
        const float2 f2 = __bfloat1622float2(p2);
        const float2 f3 = __bfloat1622float2(p3);
        a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
        b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
        l4[2 * i] = a;
        l4[2 * i + 1] = b;
    }
    for (int64_t i = (n8 << 3) + tid; i < n_elems; i += stride) {
        uint16_t raw = *(const volatile uint16_t*) (reinterpret_cast<const uint16_t*>(peer_dev) + i);
        __nv_bfloat16 bf;
        std::memcpy(&bf, &raw, 2);
        dst[i] += __bfloat162float(bf);
    }
}

__global__ void tp_pack_fp16_kernel(const float* __restrict__ src,
                                    __half* __restrict__ dst,
                                    int64_t n_elems) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n8 = n_elems >> 3;
    const float4* l4 = reinterpret_cast<const float4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = tid; i < n8; i += stride) {
        const float4 a = l4[2 * i];
        const float4 b = l4[2 * i + 1];
        const __half2 p0 = __floats2half2_rn(a.x, a.y);
        const __half2 p1 = __floats2half2_rn(a.z, a.w);
        const __half2 p2 = __floats2half2_rn(b.x, b.y);
        const __half2 p3 = __floats2half2_rn(b.z, b.w);
        uint4 v;
        std::memcpy(&v.x, &p0, 4);
        std::memcpy(&v.y, &p1, 4);
        std::memcpy(&v.z, &p2, 4);
        std::memcpy(&v.w, &p3, 4);
        d4[i] = v;
    }
    for (int64_t i = (n8 << 3) + tid; i < n_elems; i += stride) {
        dst[i] = __float2half(src[i]);
    }
}

__global__ void tp_unpack_add_fp16_kernel(float* __restrict__ dst,
                                          const __half* __restrict__ peer_dev,
                                          int64_t n_elems) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n8 = n_elems >> 3;
    float4* l4 = reinterpret_cast<float4*>(dst);
    const uint4* p4 = reinterpret_cast<const uint4*>(peer_dev);
    for (int64_t i = tid; i < n8; i += stride) {
        float4 a = l4[2 * i];
        float4 b = l4[2 * i + 1];
        const uint4 v = load_cv_u4(p4 + i);
        __half2 p0, p1, p2, p3;
        std::memcpy(&p0, &v.x, 4);
        std::memcpy(&p1, &v.y, 4);
        std::memcpy(&p2, &v.z, 4);
        std::memcpy(&p3, &v.w, 4);
        const float2 f0 = __half22float2(p0);
        const float2 f1 = __half22float2(p1);
        const float2 f2 = __half22float2(p2);
        const float2 f3 = __half22float2(p3);
        a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
        b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
        l4[2 * i] = a;
        l4[2 * i + 1] = b;
    }
    for (int64_t i = (n8 << 3) + tid; i < n_elems; i += stride) {
        uint16_t raw = *(const volatile uint16_t*) (reinterpret_cast<const uint16_t*>(peer_dev) + i);
        __half hf;
        std::memcpy(&hf, &raw, 2);
        dst[i] += __half2float(hf);
    }
}

__global__ void tp_pack_q8_kernel(const float* __restrict__ src,
                                  int8_t* __restrict__ qd,
                                  half* __restrict__ qs,
                                  int64_t n_elems) {
    const int64_t blk = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t nblk = n_elems >> 5;
    const int64_t bstride = (int64_t) gridDim.x * (blockDim.x >> 5);
    const int lane = threadIdx.x & 31;
    for (int64_t b = blk; b < nblk; b += bstride) {
        const float v = src[b * 32 + lane];
        float am = fabsf(v);
        for (int mask = 16; mask > 0; mask >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, mask));
        }
        const float d = am * (1.0f / 127.0f);
        const float id = am > 0.0f ? 127.0f / am : 0.0f;
        int q = __float2int_rn(v * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qd[b * 32 + lane] = (int8_t) q;
        if (lane == 0) qs[b] = __float2half(d);
    }
}

__global__ void tp_unpack_add_q8_kernel(float* __restrict__ dst,
                                        const int8_t* __restrict__ qd,
                                        const half* __restrict__ qs,
                                        int64_t n_elems) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n4 = n_elems >> 2;
    float4* l4 = reinterpret_cast<float4*>(dst);
    const char4* q4 = reinterpret_cast<const char4*>(qd);
    for (int64_t i = tid; i < n4; i += stride) {
        const float d = __half2float(qs[i >> 3]);
        const char4 c = q4[i];
        float4 a = l4[i];
        a.x += d * (float) c.x;
        a.y += d * (float) c.y;
        a.z += d * (float) c.z;
        a.w += d * (float) c.w;
        l4[i] = a;
    }
}

}  // namespace

__global__ void tp_signal_flag_kernel(volatile uint32_t* __restrict__ flag, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(flag), "r"(val) : "memory");
#else
    __threadfence_system();
    *flag = val;
#endif
}

__global__ void tp_wait_flag_kernel(volatile uint32_t* __restrict__ flag, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t pf = 0;
    for (;;) {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(flag) : "memory");
        if ((int32_t) (pf - val) >= 0) break;
        __nanosleep(32);
    }
#else
    while ((int32_t) (*flag - val) < 0) {}
    __threadfence_system();
#endif
}

__global__ void tp_push_logits_f32_kernel(const float* __restrict__ src,
                                          float* __restrict__ peer_dst,
                                          int64_t n_elems) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n4 = n_elems >> 2;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(peer_dst);
    for (int64_t i = tid; i < n4; i += stride) store_wt_u4(d4 + i, s4[i]);
    for (int64_t i = (n4 << 2) + tid; i < n_elems; i += stride) *(volatile float*) (peer_dst + i) = src[i];
}

__global__ void tp_scatter_logits_2d_kernel(const float* __restrict__ src,
                                            float* __restrict__ dst,
                                            int T,
                                            int64_t src_cols,
                                            int64_t dst_stride,
                                            int64_t dst_col_off) {
    const int row = blockIdx.y;
    if (row >= T) return;
    const float* s = src + (size_t) row * (size_t) src_cols;
    float* d = dst + (size_t) row * (size_t) dst_stride + (size_t) dst_col_off;
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n4 = src_cols >> 2;
    if ((((uintptr_t) s | (uintptr_t) d) & 15u) == 0) {
        const float4* s4 = reinterpret_cast<const float4*>(s);
        float4* d4 = reinterpret_cast<float4*>(d);
        for (int64_t i = tid; i < n4; i += stride) d4[i] = s4[i];
        for (int64_t i = (n4 << 2) + tid; i < src_cols; i += stride) d[i] = s[i];
    } else {
        for (int64_t i = tid; i < src_cols; i += stride) d[i] = s[i];
    }
}

__global__ void tp_push_bytes_kernel(const uint8_t* __restrict__ src,
                                     uint8_t* __restrict__ peer_dst,
                                     size_t n_bytes) {
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const size_t n16 = n_bytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(peer_dst);
    for (size_t i = tid; i < n16; i += stride) store_wt_u4(d4 + i, s4[i]);
    for (size_t i = (n16 << 4) + tid; i < n_bytes; i += stride) *(volatile uint8_t*) (peer_dst + i) = src[i];
}

__global__ void tp_copy_i32_local_kernel(const int32_t* __restrict__ src, int32_t* __restrict__ dst, int64_t n_ints) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t n4 = n_ints >> 2;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = tid; i < n4; i += stride) d4[i] = load_cv_u4(s4 + i);
    for (int64_t i = (n4 << 2) + tid; i < n_ints; i += stride) dst[i] = ((const volatile int32_t*) src)[i];
}

__global__ void __launch_bounds__(512)
tp_qsa_push_sel_dec_kernel(const int32_t* __restrict__ src, int32_t* __restrict__ peer_dst,
                           int n_ints, volatile uint32_t* __restrict__ peer_flag, uint32_t sig_val) {
    const int n4 = n_ints >> 2;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(peer_dst);
    for (int i = (int) threadIdx.x; i < n4; i += (int) blockDim.x) store_wt_u4(d4 + i, s4[i]);
    for (int i = (n4 << 2) + (int) threadIdx.x; i < n_ints; i += (int) blockDim.x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(peer_dst + i), "r"((uint32_t) src[i]) : "memory");
#else
        *(volatile int32_t*) (peer_dst + i) = src[i];
#endif
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(peer_flag), "r"(sig_val) : "memory");
#else
        __threadfence_system();
        *peer_flag = sig_val;
#endif
    }
}

__global__ void __launch_bounds__(512)
tp_qsa_recv_sel_dec_kernel(const int32_t* __restrict__ my_src, int32_t* __restrict__ dst,
                           int n_ints, volatile uint32_t* __restrict__ my_flag,
                           uint32_t wait_val, int reset_after) {
    if (threadIdx.x == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint32_t pf = 0;
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(pf) : "l"(my_flag) : "memory");
            if ((int32_t) (pf - wait_val) >= 0) break;
            __nanosleep(32);
        }
#else
        while ((int32_t) (*my_flag - wait_val) < 0) {}
        __threadfence_system();
#endif
    }
    __syncthreads();
    const int n4 = n_ints >> 2;
    const uint4* s4 = reinterpret_cast<const uint4*>(my_src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int i = (int) threadIdx.x; i < n4; i += (int) blockDim.x) d4[i] = load_cv_u4(s4 + i);
    for (int i = (n4 << 2) + (int) threadIdx.x; i < n_ints; i += (int) blockDim.x) {
        dst[i] = ((const volatile int32_t*) my_src)[i];
    }
    if (reset_after) {
        __syncthreads();
        if (threadIdx.x == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(my_flag), "r"(0u) : "memory");
#else
            __threadfence_system();
            *my_flag = 0u;
#endif
        }
    }
}


TpComm::~TpComm() {
    release();
}

void TpComm::release_pipe() {
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    for (int r = 0; r < 2; ++r) {
        if (!pipe_init_[r] && !s_rx_[r] && !d_tx_[r][0] && !d_rx_[r][0] && !d_dec_buf_[r] && !d_flag_[r] && !d_p2p_tx_[r][0]) continue;
        cudaSetDevice(dev_[r]);
        if (s_rx_[r] != nullptr) {
            cudaStreamDestroy((cudaStream_t) s_rx_[r]);
            s_rx_[r] = nullptr;
        }
        if (ev_bar_[r] != nullptr) {
            cudaEventDestroy((cudaEvent_t) ev_bar_[r]);
            ev_bar_[r] = nullptr;
        }
        if (ev_done_[r] != nullptr) {
            cudaEventDestroy((cudaEvent_t) ev_done_[r]);
            ev_done_[r] = nullptr;
        }
        if (d_dec_buf_[r] != nullptr) {
            cudaFree(d_dec_buf_[r]);
            d_dec_buf_[r] = nullptr;
        }
        if (d_flag_[r] != nullptr) {
            cudaFree(d_flag_[r]);
            d_flag_[r] = nullptr;
        }
        if (d_p2p_qsa_sel_[r] != nullptr) { cudaFree(d_p2p_qsa_sel_[r]); d_p2p_qsa_sel_[r] = nullptr; }
        if (d_p2p_qsa_flag_[r] != nullptr) { cudaFree(d_p2p_qsa_flag_[r]); d_p2p_qsa_flag_[r] = nullptr; }
        if (d_p2p_qsa_pf_sel_[r] != nullptr) { cudaFree(d_p2p_qsa_pf_sel_[r]); d_p2p_qsa_pf_sel_[r] = nullptr; }
        if (d_p2p_qsa_pf_rdy_[r] != nullptr) { cudaFree(d_p2p_qsa_pf_rdy_[r]); d_p2p_qsa_pf_rdy_[r] = nullptr; }
        if (d_p2p_qsa_pf_ack_[r] != nullptr) { cudaFree(d_p2p_qsa_pf_ack_[r]); d_p2p_qsa_pf_ack_[r] = nullptr; }
        if (d_p2p_logits_flag_[r] != nullptr) { cudaFree(d_p2p_logits_flag_[r]); d_p2p_logits_flag_[r] = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (d_p2p_tx_[r][b] != nullptr) { cudaFree(d_p2p_tx_[r][b]); d_p2p_tx_[r][b] = nullptr; }
            if (d_tx_[r][b] != nullptr) { cudaFree(d_tx_[r][b]); d_tx_[r][b] = nullptr; }
            if (d_rx_[r][b] != nullptr) { cudaFree(d_rx_[r][b]); d_rx_[r][b] = nullptr; }
            if (ev_rx_[r][b] != nullptr) { cudaEventDestroy((cudaEvent_t) ev_rx_[r][b]); ev_rx_[r][b] = nullptr; }
        }
        pipe_init_[r] = false;
    }
    pipe_bytes_ = 0;
    cudaSetDevice(prev_dev);
}

bool TpComm::ensure_pipe(int rank) {
    if (pipe_init_[rank]) return true;
    const size_t slot_bytes = slot_floats_ * sizeof(float);
    if (slot_bytes == 0) return false;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(dev_[rank]);
    pipe_bytes_ = slot_bytes;
    int low_p = 0, high_p = 0;
    cudaDeviceGetStreamPriorityRange(&low_p, &high_p);
    cudaStream_t srx = nullptr;
    cudaEvent_t eb = nullptr, ed = nullptr;
    if (cudaStreamCreateWithPriority(&srx, cudaStreamNonBlocking, high_p) != cudaSuccess ||
        cudaEventCreateWithFlags(&eb, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ed, cudaEventDisableTiming) != cudaSuccess) {
        if (srx) cudaStreamDestroy(srx);
        if (eb) cudaEventDestroy(eb);
        if (ed) cudaEventDestroy(ed);
        cudaSetDevice(prev_dev);
        return false;
    }
    s_rx_[rank] = srx;
    ev_bar_[rank] = eb;
    ev_done_[rank] = ed;
    for (int b = 0; b < 2; ++b) {
        cudaEvent_t er = nullptr;
        if (cudaMalloc(&d_tx_[rank][b], slot_bytes) != cudaSuccess ||
            cudaMalloc(&d_rx_[rank][b], slot_bytes) != cudaSuccess ||
            cudaEventCreateWithFlags(&er, cudaEventDisableTiming) != cudaSuccess) {
            if (er) cudaEventDestroy(er);
            cudaSetDevice(prev_dev);
            return false;
        }
        ev_rx_[rank][b] = er;
    }
    pipe_init_[rank] = true;
    cudaSetDevice(prev_dev);
    return true;
}

void TpComm::release() {
    release_pipe();
    for (int r = 0; r < 2; ++r) {
        if (h_buf_[r] != nullptr) {
            cudaFreeHost(h_buf_[r]);
            h_buf_[r] = nullptr;
        }
        if (h_flag_[r] != nullptr) {
            cudaFreeHost(h_flag_[r]);
            h_flag_[r] = nullptr;
        }
        for (int j = 0; j < 2; ++j) {
            m_buf_[r][j] = nullptr;
            m_flag_[r][j] = nullptr;
        }
    }
    p2p_ = false;
    p2p_dec_ = false;
    max_floats_ = 0;
    slot_floats_ = 0;
}

bool TpComm::init(int dev0, int dev1, size_t max_floats, std::string& err) {
    release();
    dev_[0] = dev0;
    dev_[1] = dev1;
    slot_floats_ = (max_floats + 63u) & ~size_t(63u);
    max_floats_ = slot_floats_ * kRingSlots;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    {
        const char* pe = std::getenv("STRATA_TP_AR_P2P");
        const bool want = pe == nullptr || std::atoi(pe) != 0;
        int can01 = 0, can10 = 0;
        if (want) {
            cudaDeviceCanAccessPeer(&can01, dev_[0], dev_[1]);
            cudaDeviceCanAccessPeer(&can10, dev_[1], dev_[0]);
        }
        if (want && can01 != 0 && can10 != 0) {
            cudaSetDevice(dev_[0]);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(dev_[1], 0);
            if (e0 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e0 = cudaSuccess; }
            cudaSetDevice(dev_[1]);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(dev_[0], 0);
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); e1 = cudaSuccess; }
            if (e0 == cudaSuccess && e1 == cudaSuccess) {
                bool alloc_ok = true;
                const size_t dec_bytes = kRingSlots * kP2pDecSlotFloats * sizeof(float);
                const size_t pipe_tx_bytes = (size_t) kP2pPipeElems * sizeof(uint16_t);
                for (int r = 0; r < 2 && alloc_ok; ++r) {
                    cudaSetDevice(dev_[r]);
                    if (cudaMalloc((void**) &d_dec_buf_[r], dec_bytes) != cudaSuccess ||
                        cudaMalloc((void**) &d_flag_[r], 64) != cudaSuccess) {
                        alloc_ok = false;
                        break;
                    }
                    cudaMemset(d_dec_buf_[r], 0, dec_bytes);
                    cudaMemset(d_flag_[r], 0, 64);
                    const size_t qsa_sel_bytes = kP2pQsaSlots * kP2pQsaSelInts * sizeof(int32_t);
                    const size_t qsa_flag_bytes = kP2pQsaSlots * 64u;
                    const size_t qsa_pf_bytes = (size_t) kP2pQsaPfRingSlots * kP2pQsaPfSlotBytes;
                    if (cudaMalloc((void**) &d_p2p_qsa_sel_[r], qsa_sel_bytes) == cudaSuccess &&
                        cudaMalloc((void**) &d_p2p_qsa_flag_[r], qsa_flag_bytes) == cudaSuccess &&
                        cudaMalloc((void**) &d_p2p_qsa_pf_sel_[r], qsa_pf_bytes) == cudaSuccess &&
                        cudaMalloc((void**) &d_p2p_qsa_pf_rdy_[r], 64) == cudaSuccess &&
                        cudaMalloc((void**) &d_p2p_qsa_pf_ack_[r], 64) == cudaSuccess) {
                        cudaMemset(d_p2p_qsa_sel_[r], 0, qsa_sel_bytes);
                        cudaMemset(d_p2p_qsa_flag_[r], 0, qsa_flag_bytes);
                        cudaMemset(d_p2p_qsa_pf_sel_[r], 0, qsa_pf_bytes);
                        cudaMemset(d_p2p_qsa_pf_rdy_[r], 0, 64);
                        cudaMemset(d_p2p_qsa_pf_ack_[r], 0, 64);
                        if (cudaMalloc((void**) &d_p2p_logits_flag_[r], 64) == cudaSuccess) {
                            cudaMemset(d_p2p_logits_flag_[r], 0, 64);
                        } else {
                            (void) cudaGetLastError();
                            d_p2p_logits_flag_[r] = nullptr;
                        }
                    } else {
                        (void) cudaGetLastError();
                        if (d_p2p_qsa_sel_[r]) { cudaFree(d_p2p_qsa_sel_[r]); d_p2p_qsa_sel_[r] = nullptr; }
                        if (d_p2p_qsa_flag_[r]) { cudaFree(d_p2p_qsa_flag_[r]); d_p2p_qsa_flag_[r] = nullptr; }
                        if (d_p2p_qsa_pf_sel_[r]) { cudaFree(d_p2p_qsa_pf_sel_[r]); d_p2p_qsa_pf_sel_[r] = nullptr; }
                        if (d_p2p_qsa_pf_rdy_[r]) { cudaFree(d_p2p_qsa_pf_rdy_[r]); d_p2p_qsa_pf_rdy_[r] = nullptr; }
                        if (d_p2p_qsa_pf_ack_[r]) { cudaFree(d_p2p_qsa_pf_ack_[r]); d_p2p_qsa_pf_ack_[r] = nullptr; }
                    }
                    for (int b = 0; b < 2; ++b) {
                        if (cudaMalloc(&d_p2p_tx_[r][b], pipe_tx_bytes) != cudaSuccess) {
                            alloc_ok = false;
                            break;
                        }
                    }
                }
                if (alloc_ok) {
                    p2p_ = true;
                    const char* pdec = std::getenv("STRATA_TP_AR_P2P_DECODE");
                    p2p_dec_ = (pdec == nullptr || std::atoi(pdec) != 0);
                } else {
                    (void) cudaGetLastError();
                    for (int r = 0; r < 2; ++r) {
                        cudaSetDevice(dev_[r]);
                        if (d_dec_buf_[r]) { cudaFree(d_dec_buf_[r]); d_dec_buf_[r] = nullptr; }
                        if (d_flag_[r]) { cudaFree(d_flag_[r]); d_flag_[r] = nullptr; }
                        for (int b = 0; b < 2; ++b) {
                            if (d_p2p_tx_[r][b]) { cudaFree(d_p2p_tx_[r][b]); d_p2p_tx_[r][b] = nullptr; }
                        }
                    }
                }
            }
            std::fprintf(stderr, "strata tp_comm: NVLink/P2P %s (decode=%s, CUDA%d <-> CUDA%d)\n",
                         p2p_ ? "enabled" : "off (host route)",
                         p2p_dec_ ? "p2p" : "host",
                         dev_[0], dev_[1]);
        }
        cudaSetDevice(prev_dev);
    }
    const unsigned int flags = cudaHostAllocMapped | cudaHostAllocPortable;
    const size_t host_floats = p2p_ ? (kRingSlots * kP2pDecSlotFloats) : max_floats_;
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(dev_[r]);
        if (cudaHostAlloc((void**) &h_buf_[r], host_floats * sizeof(float), flags) != cudaSuccess ||
            cudaHostAlloc((void**) &h_flag_[r], 64, flags) != cudaSuccess) {
            err = "TpComm: cudaHostAlloc failed";
            cudaSetDevice(prev_dev);
            release();
            return false;
        }
        std::memset(h_buf_[r], 0, host_floats * sizeof(float));
        std::memset(h_flag_[r], 0, 64);
    }
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(dev_[r]);
        for (int j = 0; j < 2; ++j) {
            if (cudaHostGetDevicePointer((void**) &m_buf_[r][j], h_buf_[j], 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &m_flag_[r][j], h_flag_[j], 0) != cudaSuccess) {
                err = "TpComm: cudaHostGetDevicePointer failed";
                cudaSetDevice(prev_dev);
                release();
                return false;
            }
        }
    }
    cudaSetDevice(prev_dev);
    reset(0);
    return true;
}

void TpComm::reset(uint32_t base) {
    if (h_flag_[0] != nullptr) *(volatile uint32_t*) h_flag_[0] = base;
    if (h_flag_[1] != nullptr) *(volatile uint32_t*) h_flag_[1] = base;
    if (d_flag_[0] != nullptr || d_flag_[1] != nullptr) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        for (int r = 0; r < 2; ++r) {
            if (d_flag_[r] != nullptr) {
                cudaSetDevice(dev_[r]);
                cudaMemcpy(d_flag_[r], &base, sizeof(uint32_t), cudaMemcpyHostToDevice);
                if (d_p2p_qsa_flag_[r] != nullptr) cudaMemset(d_p2p_qsa_flag_[r], 0, kP2pQsaSlots * 64u);
                if (d_p2p_qsa_pf_rdy_[r] != nullptr) cudaMemset(d_p2p_qsa_pf_rdy_[r], 0, 64);
                if (d_p2p_qsa_pf_ack_[r] != nullptr) cudaMemset(d_p2p_qsa_pf_ack_[r], 0, 64);
            }
        }
        qsa_pf_step_[0][0] = qsa_pf_step_[0][1] = qsa_pf_step_[1][0] = qsa_pf_step_[1][1] = 0;
        cudaSetDevice(prev_dev);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void TpComm::allreduce_add(float* local_buf, int n_elems, uint32_t step, int rank, void* stream) {
    static const int dec_mode = [] {
        const char* d = std::getenv("STRATA_TP_AR_DECODE");
        const char* v = (d != nullptr && d[0] != '\0') ? d : std::getenv("STRATA_TP_AR_MODE");
        if (v == nullptr) return 1;
        if (std::strcmp(v, "fp32") == 0 || std::strcmp(v, "0") == 0) return 0;
        if (std::strcmp(v, "fp16") == 0 || std::strcmp(v, "half") == 0) return 2;
        return 1;
    }();
    static const bool vram_flag_on = [] {
        const char* v = std::getenv("STRATA_TP_AR_VRAM_FLAG");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool use_p2p = p2p_dec_ && (size_t) n_elems <= kP2pDecSlotFloats;
    const bool push_p2p = use_p2p && vram_flag_on && d_flag_[0] != nullptr && d_flag_[1] != nullptr;
    // Push-style NVLink P2P: write directly to peer's VRAM (posted NVLink writes), release-write peer's VRAM flag,
    // poll OWN local VRAM flag (zero PCIe/NVLink polling traffic), then read peer's data from OWN local VRAM!
    float* my_base = push_p2p ? d_dec_buf_[1 - rank] : (use_p2p ? d_dec_buf_[rank] : m_buf_[rank][rank]);
    const float* peer_base = push_p2p ? d_dec_buf_[rank] : (use_p2p ? d_dec_buf_[1 - rank] : m_buf_[rank][1 - rank]);
    volatile uint32_t* sig_flag = push_p2p ? d_flag_[1 - rank] : m_flag_[rank][rank];
    volatile uint32_t* wait_flag = push_p2p ? d_flag_[rank] : m_flag_[rank][1 - rank];
    const size_t s_floats = use_p2p ? kP2pDecSlotFloats : (p2p_ ? kP2pDecSlotFloats : slot_floats_);

    if (dec_mode >= 1 && (n_elems & 7) == 0 && (size_t) n_elems * 2u <= s_floats * sizeof(float)) {
        const int n8 = n_elems >> 3;
        if (dec_mode == 2) {
            if (n8 <= 1024) {
                tp_allreduce_fp16_reg_kernel<1><<<1, 1024, 0, (cudaStream_t) stream>>>(
                    local_buf, my_base, peer_base, sig_flag, wait_flag, n_elems, s_floats, step);
            } else if (n8 <= 2048) {
                tp_allreduce_fp16_reg_kernel<2><<<1, 1024, 0, (cudaStream_t) stream>>>(
                    local_buf, my_base, peer_base, sig_flag, wait_flag, n_elems, s_floats, step);
            } else if (n8 <= 3072) {
                tp_allreduce_fp16_reg_kernel<3><<<1, 1024, 0, (cudaStream_t) stream>>>(
                    local_buf, my_base, peer_base, sig_flag, wait_flag, n_elems, s_floats, step);
            } else if (n8 <= 5120) {
                tp_allreduce_fp16_reg_kernel<5><<<1, 1024, 0, (cudaStream_t) stream>>>(
                    local_buf, my_base, peer_base, sig_flag, wait_flag, n_elems, s_floats, step);
            } else {
                tp_allreduce_fp16_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(
                    local_buf, my_base, peer_base, sig_flag, wait_flag, n_elems, s_floats, step);
            }
        } else {
            if (n8 <= 1024) {
                tp_allreduce_bf16_reg_kernel<1><<<1, 1024, 0, (cudaStream_t) stream>>>(
                    local_buf, my_base, peer_base, sig_flag, wait_flag, n_elems, s_floats, step);
            } else if (n8 <= 2048) {
                tp_allreduce_bf16_reg_kernel<2><<<1, 1024, 0, (cudaStream_t) stream>>>(
                    local_buf, my_base, peer_base, sig_flag, wait_flag, n_elems, s_floats, step);
            } else if (n8 <= 3072) {
                tp_allreduce_bf16_reg_kernel<3><<<1, 1024, 0, (cudaStream_t) stream>>>(
                    local_buf, my_base, peer_base, sig_flag, wait_flag, n_elems, s_floats, step);
            } else if (n8 <= 5120) {
                tp_allreduce_bf16_reg_kernel<5><<<1, 1024, 0, (cudaStream_t) stream>>>(
                    local_buf, my_base, peer_base, sig_flag, wait_flag, n_elems, s_floats, step);
            } else {
                tp_allreduce_bf16_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(
                    local_buf, my_base, peer_base, sig_flag, wait_flag, n_elems, s_floats, step);
            }
        }
        return;
    }
    const int threads = n_elems > 32768 ? 1024 : 512;
    tp_allreduce_kernel<<<1, threads, 0, (cudaStream_t) stream>>>(
        local_buf, my_base, peer_base,
        sig_flag, wait_flag, n_elems, s_floats, step);
}

void TpComm::allreduce_add_large(float* local_buf, int64_t n_elems, uint32_t& step, int rank, void* stream) {
    if (n_elems <= 0 || slot_floats_ == 0) return;
    // Mode: "bf16" (1), "q8" (2), "fp16"/"half" (3, hardware on sm_75+), "fp32" (0)
    static const int ar_mode = [] {
        const char* v = std::getenv("STRATA_TP_AR_MODE");
        if (v == nullptr) return 1;
        if (std::strcmp(v, "fp32") == 0 || std::strcmp(v, "0") == 0) return 0;
        if (std::strcmp(v, "q8") == 0 || std::strcmp(v, "2") == 0) return 2;
        if (std::strcmp(v, "fp16") == 0 || std::strcmp(v, "half") == 0 || std::strcmp(v, "3") == 0) return 3;
        return 1;
    }();
    const cudaStream_t cs = (cudaStream_t) stream;
    int eff_mode = ar_mode;
    if (eff_mode == 2 && (n_elems & 31) != 0) eff_mode = 1;

    if (p2p_ && (eff_mode == 1 || eff_mode == 3) && d_p2p_tx_[0][0] != nullptr && d_p2p_tx_[1][0] != nullptr) {
        static const bool vram_flag_on = [] {
            const char* v = std::getenv("STRATA_TP_AR_VRAM_FLAG");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool push_p2p = vram_flag_on && d_flag_[0] != nullptr && d_flag_[1] != nullptr;
        volatile uint32_t* sig_flag = push_p2p ? d_flag_[1 - rank] : m_flag_[rank][rank];
        volatile uint32_t* wait_flag = push_p2p ? d_flag_[rank] : m_flag_[rank][1 - rank];
        const int64_t cap = kP2pPipeElems;
        for (int64_t off = 0; off < n_elems; off += cap) {
            const int64_t chunk = (n_elems - off) < cap ? (n_elems - off) : cap;
            const uint32_t cur_step = ++step;
            const int b = (int) (cur_step & 1u);
            void* tx_dst = push_p2p ? d_p2p_tx_[1 - rank][b] : d_p2p_tx_[rank][b];
            const void* rx_src = push_p2p ? d_p2p_tx_[rank][b] : d_p2p_tx_[1 - rank][b];
            const int64_t n8 = (chunk + 7) >> 3;
            const int blocks = (int) ((n8 + 255) / 256 < 512 ? (n8 + 255) / 256 : 512);
            if (eff_mode == 3) {
                tp_pack_fp16_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs>>>(
                    local_buf + off, reinterpret_cast<__half*>(tx_dst), chunk);
                tp_barrier_kernel<<<1, 1, 0, cs>>>(sig_flag, wait_flag, cur_step);
                tp_unpack_add_fp16_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs>>>(
                    local_buf + off, reinterpret_cast<const __half*>(rx_src), chunk);
            } else {
                tp_pack_bf16_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs>>>(
                    local_buf + off, reinterpret_cast<__nv_bfloat16*>(tx_dst), chunk);
                tp_barrier_kernel<<<1, 1, 0, cs>>>(sig_flag, wait_flag, cur_step);
                tp_unpack_add_bf16_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs>>>(
                    local_buf + off, reinterpret_cast<const __nv_bfloat16*>(rx_src), chunk);
            }
        }
        return;
    }

    if (!p2p_ && eff_mode >= 1 && ensure_pipe(rank)) {
        const size_t slot_bytes = slot_floats_ * sizeof(float);
        const int64_t max_q8 = ((int64_t) (slot_bytes * 32u / 34u)) & ~int64_t(255);
        const int64_t max_bf16 = ((int64_t) (slot_floats_ * 2u)) & ~int64_t(255);
        // Pipelined chunks keep GPU-host bridge fed full-duplex: cap chunk at 8M elements (~16 MB bf16/fp16 / ~8.5 MB q8)
        const int64_t raw_cap = eff_mode == 2 ? max_q8 : max_bf16;
        const int64_t cap = raw_cap < (8LL << 20) ? raw_cap : (8LL << 20);
        const cudaStream_t srx = (cudaStream_t) s_rx_[rank];
        const cudaEvent_t eb = (cudaEvent_t) ev_bar_[rank];
        const cudaEvent_t ed = (cudaEvent_t) ev_done_[rank];
        int b = 0;
        int64_t k = 0;
        for (int64_t off = 0; off < n_elems; off += cap, ++k) {
            const int64_t chunk = (n_elems - off) < cap ? (n_elems - off) : cap;
            const uint32_t cur_step = ++step;
            const size_t slot_off = (size_t) (cur_step & (TpComm::kRingSlots - 1u)) * slot_floats_;
            uint8_t* h_mine = reinterpret_cast<uint8_t*>(h_buf_[rank] + slot_off);
            const uint8_t* h_peer = reinterpret_cast<const uint8_t*>(h_buf_[1 - rank] + slot_off);
            if (k >= 2) cudaStreamWaitEvent(cs, (cudaEvent_t) ev_rx_[rank][b], 0);
            size_t tx_bytes = 0;
            if (eff_mode == 2) {
                const int64_t nblk = chunk >> 5;
                const int blocks = (int) ((nblk + 7) / 8 < 256 ? (nblk + 7) / 8 : 256);
                int8_t* qd = reinterpret_cast<int8_t*>(d_tx_[rank][b]);
                half* qs = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(d_tx_[rank][b]) + (size_t) chunk);
                tp_pack_q8_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs>>>(local_buf + off, qd, qs, chunk);
                tx_bytes = (size_t) chunk + (size_t) nblk * sizeof(half);
            } else if (eff_mode == 3) {
                const int64_t n8 = (chunk + 7) >> 3;
                const int blocks = (int) ((n8 + 255) / 256 < 256 ? (n8 + 255) / 256 : 256);
                tp_pack_fp16_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs>>>(
                    local_buf + off, reinterpret_cast<__half*>(d_tx_[rank][b]), chunk);
                tx_bytes = (size_t) chunk * 2u;
            } else {
                const int64_t n8 = (chunk + 7) >> 3;
                const int blocks = (int) ((n8 + 255) / 256 < 256 ? (n8 + 255) / 256 : 256);
                tp_pack_bf16_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs>>>(
                    local_buf + off, reinterpret_cast<__nv_bfloat16*>(d_tx_[rank][b]), chunk);
                tx_bytes = (size_t) chunk * 2u;
            }
            cudaMemcpyAsync(h_mine, d_tx_[rank][b], tx_bytes, cudaMemcpyDeviceToHost, cs);
            tp_barrier_kernel<<<1, 1, 0, cs>>>(m_flag_[rank][rank], m_flag_[rank][1 - rank], cur_step);
            cudaEventRecord(eb, cs);

            cudaStreamWaitEvent(srx, eb, 0);
            cudaMemcpyAsync(d_rx_[rank][b], h_peer, tx_bytes, cudaMemcpyHostToDevice, srx);
            if (eff_mode == 2) {
                const int64_t n4 = chunk >> 2;
                const int blocks = (int) ((n4 + 255) / 256 < 256 ? (n4 + 255) / 256 : 256);
                const int8_t* qd = reinterpret_cast<const int8_t*>(d_rx_[rank][b]);
                const half* qs = reinterpret_cast<const half*>(reinterpret_cast<const uint8_t*>(d_rx_[rank][b]) + (size_t) chunk);
                tp_unpack_add_q8_kernel<<<blocks > 0 ? blocks : 1, 256, 0, srx>>>(local_buf + off, qd, qs, chunk);
            } else if (eff_mode == 3) {
                const int64_t n8 = (chunk + 7) >> 3;
                const int blocks = (int) ((n8 + 255) / 256 < 256 ? (n8 + 255) / 256 : 256);
                tp_unpack_add_fp16_kernel<<<blocks > 0 ? blocks : 1, 256, 0, srx>>>(
                    local_buf + off, reinterpret_cast<const __half*>(d_rx_[rank][b]), chunk);
            } else {
                const int64_t n8 = (chunk + 7) >> 3;
                const int blocks = (int) ((n8 + 255) / 256 < 256 ? (n8 + 255) / 256 : 256);
                tp_unpack_add_bf16_kernel<<<blocks > 0 ? blocks : 1, 256, 0, srx>>>(
                    local_buf + off, reinterpret_cast<const __nv_bfloat16*>(d_rx_[rank][b]), chunk);
            }
            cudaEventRecord((cudaEvent_t) ev_rx_[rank][b], srx);
            b ^= 1;
        }
        cudaEventRecord(ed, srx);
        cudaStreamWaitEvent(cs, ed, 0);
        return;
    }

    const size_t host_slot_floats = p2p_ ? kP2pDecSlotFloats : slot_floats_;
    for (int64_t off = 0; off < n_elems; ) {
        const int64_t rem = n_elems - off;
        const int64_t chunk = rem < (int64_t) host_slot_floats ? rem : (int64_t) host_slot_floats;
        const uint32_t cur_step = ++step;
        if (chunk <= 32768) {
            tp_allreduce_kernel<<<1, 256, 0, cs>>>(
                local_buf + off, m_buf_[rank][rank], m_buf_[rank][1 - rank],
                m_flag_[rank][rank], m_flag_[rank][1 - rank], (int) chunk, host_slot_floats, cur_step);
        } else {
            const size_t slot_off = (size_t) (cur_step & (TpComm::kRingSlots - 1u)) * host_slot_floats;
            const int64_t n4 = (chunk + 3) >> 2;
            const int blocks = (int) ((n4 + 255) / 256 < 256 ? (n4 + 255) / 256 : 256);
            tp_push_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs>>>(
                local_buf + off, m_buf_[rank][rank] + slot_off, chunk);
            tp_barrier_kernel<<<1, 1, 0, cs>>>(
                m_flag_[rank][rank], m_flag_[rank][1 - rank], cur_step);
            tp_pull_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs>>>(
                local_buf + off, m_buf_[rank][1 - rank] + slot_off, chunk);
        }
        off += chunk;
    }
}

void TpComm::p2p_push_qsa_sel_dec(const int32_t* src, int slot, int dst_off_ints, int n_ints,
                                  uint32_t sig_val, int rank, void* stream) {
    if (!p2p_qsa_ready() || src == nullptr || n_ints <= 0 || slot < 0 || (size_t) slot >= kP2pQsaSlots) return;
    const int peer = 1 - rank;
    int32_t* peer_dst = d_p2p_qsa_sel_[peer] + (size_t) slot * kP2pQsaSelInts + (size_t) dst_off_ints;
    volatile uint32_t* peer_flag = d_p2p_qsa_flag_[peer] + (size_t) slot * 16u;
    tp_qsa_push_sel_dec_kernel<<<1, 512, 0, (cudaStream_t) stream>>>(src, peer_dst, n_ints, peer_flag, sig_val);
}

void TpComm::p2p_recv_qsa_sel_dec(int32_t* dst, int slot, int src_off_ints, int n_ints,
                                  uint32_t wait_val, bool reset_after, int rank, void* stream) {
    if (!p2p_qsa_ready() || dst == nullptr || n_ints <= 0 || slot < 0 || (size_t) slot >= kP2pQsaSlots) return;
    const int32_t* my_src = d_p2p_qsa_sel_[rank] + (size_t) slot * kP2pQsaSelInts + (size_t) src_off_ints;
    volatile uint32_t* my_flag = d_p2p_qsa_flag_[rank] + (size_t) slot * 16u;
    tp_qsa_recv_sel_dec_kernel<<<1, 512, 0, (cudaStream_t) stream>>>(
        my_src, dst, n_ints, my_flag, wait_val, reset_after ? 1 : 0);
}

void TpComm::p2p_push_qsa_sel_pf(const int32_t* src, int64_t n_ints, int rank, void* stream) {
    if (!p2p_qsa_ready() || d_p2p_qsa_pf_sel_[0] == nullptr || src == nullptr || n_ints <= 0) return;
    const int ring_slots = kP2pQsaPfRingSlots;
    const size_t slot_bytes = kP2pQsaPfSlotBytes;
    const int64_t slot_ints = (int64_t) (slot_bytes / sizeof(int32_t));
    const int peer = 1 - rank;
    const cudaStream_t cs = (cudaStream_t) stream;
    for (int64_t off = 0; off < n_ints; off += slot_ints) {
        const int64_t chunk = (n_ints - off < slot_ints) ? (n_ints - off) : slot_ints;
        const uint32_t step = ++qsa_pf_step_[rank][rank];
        if (step > (uint32_t) ring_slots) {
            tp_wait_flag_kernel<<<1, 1, 0, cs>>>(d_p2p_qsa_pf_ack_[rank], step - (uint32_t) ring_slots);
        }
        uint8_t* peer_slot = reinterpret_cast<uint8_t*>(d_p2p_qsa_pf_sel_[peer]) +
                             (size_t) ((step - 1u) & (uint32_t) (ring_slots - 1)) * slot_bytes;
        const size_t nbytes = (size_t) chunk * sizeof(int32_t);
        const size_t n16 = (nbytes + 15u) >> 4;
        const int blocks = (int) ((n16 + 255u) / 256u < 512u ? (n16 + 255u) / 256u : 512u);
        tp_push_bytes_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs>>>(
            reinterpret_cast<const uint8_t*>(src + off), peer_slot, nbytes);
        tp_signal_flag_kernel<<<1, 1, 0, cs>>>(d_p2p_qsa_pf_rdy_[peer], step);
    }
}

void TpComm::p2p_recv_qsa_sel_pf(int32_t* dst, int64_t n_ints, int rank, void* stream) {
    if (!p2p_qsa_ready() || d_p2p_qsa_pf_sel_[0] == nullptr || dst == nullptr || n_ints <= 0) return;
    const int ring_slots = kP2pQsaPfRingSlots;
    const size_t slot_bytes = kP2pQsaPfSlotBytes;
    const int64_t slot_ints = (int64_t) (slot_bytes / sizeof(int32_t));
    const int peer = 1 - rank;
    const cudaStream_t cs = (cudaStream_t) stream;
    for (int64_t off = 0; off < n_ints; off += slot_ints) {
        const int64_t chunk = (n_ints - off < slot_ints) ? (n_ints - off) : slot_ints;
        const uint32_t step = ++qsa_pf_step_[rank][peer];
        tp_wait_flag_kernel<<<1, 1, 0, cs>>>(d_p2p_qsa_pf_rdy_[rank], step);
        const int32_t* my_slot = reinterpret_cast<const int32_t*>(
            reinterpret_cast<const uint8_t*>(d_p2p_qsa_pf_sel_[rank]) +
            (size_t) ((step - 1u) & (uint32_t) (ring_slots - 1)) * slot_bytes);
        const int64_t n4 = (chunk + 3) >> 2;
        const int blocks = (int) ((n4 + 255) / 256 < 512 ? (n4 + 255) / 256 : 512);
        tp_copy_i32_local_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs>>>(my_slot, dst + off, chunk);
        tp_signal_flag_kernel<<<1, 1, 0, cs>>>(d_p2p_qsa_pf_ack_[peer], step);
    }
}

bool TpComm::p2p_gather_logits_rank0(const float* logits0_dev, const float* logits1_dev,
                                     int T, int64_t half0, int64_t half1, int64_t full_vocab,
                                     float* full_logits_dev0, void* stream0, void* stream1) {
    if (!p2p_ || T <= 0 || half0 <= 0 || half1 <= 0 ||
        d_p2p_tx_[0][0] == nullptr || d_p2p_logits_flag_[0] == nullptr ||
        logits0_dev == nullptr || logits1_dev == nullptr || full_logits_dev0 == nullptr)
        return false;
    const size_t peer_bytes = (size_t) T * (size_t) half1 * sizeof(float);
    const size_t tx_cap = (size_t) kP2pPipeElems * sizeof(uint16_t);
    if (peer_bytes > tx_cap) return false;
    const uint32_t cur_step = ++logits_step_;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    {
        cudaSetDevice(dev_[1]);
        const cudaStream_t cs1 = (cudaStream_t) stream1;
        const int64_t n_elems = (int64_t) T * half1;
        const int64_t n4 = (n_elems + 3) >> 2;
        const int blocks = (int) ((n4 + 255) / 256 < 256 ? (n4 + 255) / 256 : 256);
        tp_push_logits_f32_kernel<<<blocks > 0 ? blocks : 1, 256, 0, cs1>>>(
            logits1_dev, reinterpret_cast<float*>(d_p2p_tx_[0][0]), n_elems);
        tp_signal_flag_kernel<<<1, 1, 0, cs1>>>(d_p2p_logits_flag_[0], cur_step);
        (void) cudaStreamQuery(cs1);
    }
    {
        cudaSetDevice(dev_[0]);
        const cudaStream_t cs0 = (cudaStream_t) stream0;
        const int bx0 = (int) (((half0 >> 2) + 255) / 256 < 128 ? ((half0 >> 2) + 255) / 256 : 128);
        tp_scatter_logits_2d_kernel<<<dim3((unsigned) (bx0 > 0 ? bx0 : 1), (unsigned) T), 256, 0, cs0>>>(
            logits0_dev, full_logits_dev0, T, half0, full_vocab, 0);
        tp_wait_flag_kernel<<<1, 1, 0, cs0>>>(d_p2p_logits_flag_[0], cur_step);
        const int bx1 = (int) (((half1 >> 2) + 255) / 256 < 128 ? ((half1 >> 2) + 255) / 256 : 128);
        tp_scatter_logits_2d_kernel<<<dim3((unsigned) (bx1 > 0 ? bx1 : 1), (unsigned) T), 256, 0, cs0>>>(
            reinterpret_cast<const float*>(d_p2p_tx_[0][0]), full_logits_dev0, T, half1, full_vocab, half0);
    }
    cudaSetDevice(prev_dev);
    return true;
}

}  // namespace strata::core
