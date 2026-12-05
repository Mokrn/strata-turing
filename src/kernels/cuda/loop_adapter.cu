// src/kernels/cuda/loop_adapter.cu - Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & CUDA kernels.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr int kCublasMinTok = 17;
constexpr float kRmsEps = 1e-6f;

static bool loop_use_fp16() {
    const char* v = std::getenv("STRATA_LOOP_FP16");
    return (v != nullptr && std::strcmp(v, "1") == 0);
}

static inline int tp2_global_v_head(int rank, int lv) {
    return (lv / 8) * 16 + rank * 8 + (lv % 8);
}

static inline int tp2_global_conv_ch(int rank, int lc) {
    if (lc < 1024) return rank * 1024 + lc;
    if (lc < 2048) return 2048 + rank * 1024 + (lc - 1024);
    const int v_off = lc - 2048;
    const int lv = v_off / 128;
    const int d  = v_off % 128;
    return 4096 + tp2_global_v_head(rank, lv) * 128 + d;
}

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

// Minimal, zero-dependency JSON parser for safetensors header & sidecar ckpt_*.json.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop_adapter: cannot open " + path; return false; }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) { err = "loop_adapter: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") continue;
        if (val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_of->second.arr.size() != 2) {
            err = "loop_adapter: malformed tensor entry '" + name + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) { err = "loop_adapter: invalid offsets for " + name; return false; }
        const uint64_t nbytes = off1 - off0;
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            ht.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) { err = "loop_adapter: truncated tensor data for " + name; return false; }

        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) { err = "loop_adapter: F32 byte size mismatch for " + name; return false; }
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: BF16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: F16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = __half2float(*reinterpret_cast<const __half*>(&src[i]));
        } else {
            err = "loop_adapter: unsupported dtype '" + dtype + "' for " + name;
            return false;
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;   // [hc_dim] FP32
    float* norm_a_w = nullptr;   // [hc_dim] FP32
    float* entry_a = nullptr;    // [entry_rank, 2 * hc_dim] FP32 (default lossless)
    float* entry_b = nullptr;    // [hc_dim, entry_rank] FP32 (default lossless)
    __half* entry_a_h = nullptr; // [entry_rank, 2 * hc_dim] FP16 (STRATA_LOOP_FP16=1)
    __half* entry_b_h = nullptr; // [hc_dim, entry_rank] FP16 (STRATA_LOOP_FP16=1)
    std::vector<float*> gs_eff;  // per extra pass [hc_dim] FP32 (already tanh-folded)
    std::vector<float*> gm_eff;  // per extra pass [hc_dim] FP32
};

struct CrossPassMixerStepDev {
    float* norm_w = nullptr;     // [hc_dim] FP32
    float* mix_a = nullptr;      // [mixer_rank, hc_dim] FP32 (default lossless)
    float* mix_b = nullptr;      // [hc_dim, mixer_rank] FP32 (default lossless)
    __half* mix_a_h = nullptr;   // [mixer_rank, hc_dim] FP16 (STRATA_LOOP_FP16=1)
    __half* mix_b_h = nullptr;   // [hc_dim, mixer_rank] FP16 (STRATA_LOOP_FP16=1)
    std::vector<float*> g_eff;   // per extra pass [hc_dim] FP32
    std::vector<float*> dk_eff;  // per extra pass [hc_dim] FP32
};

struct LoopLoraDev {
    const float* a = nullptr;        // [rank, in_dim] FP32 (default lossless)
    const float* b_eff = nullptr;    // [out_dim, rank] FP32 (default lossless)
    const __half* a_h = nullptr;     // [rank, in_dim] FP16 (STRATA_LOOP_FP16=1)
    const __half* b_eff_h = nullptr; // [out_dim, rank] FP16 (STRATA_LOOP_FP16=1)
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    bool valid() const {
        return rank > 0 && ((a != nullptr && b_eff != nullptr) || (a_h != nullptr && b_eff_h != nullptr));
    }
    bool is_fp16() const { return a_h != nullptr && b_eff_h != nullptr; }
};

struct LoopAdapterStore {
    bool ready = false;
    bool use_fp16 = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    std::vector<void*> dev_allocs;
    size_t total_vram_bytes = 0;
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;  // [core_len]

    // Core LoRAs: [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> core_loras;
    std::vector<LoopLoraDev> core_loras_dev;
    // Coda LoRAs: [coda_lora_layers][kCount]
    std::vector<LoopLoraPair> coda_loras;
    std::vector<LoopLoraDev> coda_loras_dev;

    // Fixed scratch buffers (zero token-path allocs, CUDA-Graph safe)
    float* d_lora_tmp = nullptr;        // [kChunkTok, kMaxRank] FP32
    float* d_sh_lora_tmp = nullptr;     // [kChunkTok, kMaxRank] FP32 (dedicated for shared-expert stream!)
    __half* d_lora_tmp_h = nullptr;     // [kChunkTok, kMaxRank] FP16 (STRATA_LOOP_FP16=1 prefill)
    __half* d_sh_lora_tmp_h = nullptr;  // [kChunkTok, kMaxRank] FP16 (STRATA_LOOP_FP16=1 prefill)
    float* d_f16_tmp = nullptr;         // [kChunkTok, max_f16_in_dim] (FP32 path: FP16->FP32 staging for prefill)
    int max_f16_in_dim = 0;
    __half* d_x_f16 = nullptr;          // [kChunkTok, max_stage_dim] (FP16 path: FP32->FP16 staging for prefill)
    int max_stage_dim = 0;
    float* d_ws_ns = nullptr;           // [kChunkTok, hc_dim]
    float* d_ws_na = nullptr;           // [kChunkTok, hc_dim]
    float* d_ws_rms = nullptr;          // [kChunkTok, hc]

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMalloc failed (") + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        total_vram_bytes += bytes;
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    __half* upload_f16(const std::vector<float>& v, std::string& err) {
        static_assert(sizeof(__half) == sizeof(uint16_t), "__half must be 16-bit");
        std::vector<uint16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = f16_from_f32(v[i]);
        __half* p = static_cast<__half*>(alloc_dev(h.size() * sizeof(__half), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, h.data(), h.size() * sizeof(__half), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    void reset() {
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        total_vram_bytes = 0;
        we = WorkspaceEntryDev{};
        mixers.clear();
        core_loras.clear();
        core_loras_dev.clear();
        coda_loras.clear();
        coda_loras_dev.clear();
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_lora_tmp_h = nullptr;
        d_sh_lora_tmp_h = nullptr;
        d_f16_tmp = nullptr;
        max_f16_in_dim = 0;
        d_x_f16 = nullptr;
        max_stage_dim = 0;
        d_ws_ns = nullptr;
        d_ws_na = nullptr;
        d_ws_rms = nullptr;
        ready = false;
        use_fp16 = false;
        device = -1;
    }
};

LoopAdapter g_pub;
bool g_per_pass_cond = true;
bool g_use_fp16 = false;
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}

LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

const LoopLoraDev* lookup_lora_dev(const LoopAdapter& la, const LoopAdapterStore& st, int pass, int64_t layer,
                                   LoopTarget target) {
    if (!la.loaded() || !st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < la.num_passes && layer >= la.core_start && layer < la.core_end) {
        const size_t idx = ((size_t) (pass - 1) * (size_t) la.core_len() + (size_t) (layer - la.core_start)) *
                               (size_t) LoopTarget::kCount +
                           (size_t) ti;
        if (idx < st.core_loras_dev.size() && st.core_loras_dev[idx].valid()) return &st.core_loras_dev[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= la.core_end && layer < la.core_end + la.coda_lora_layers) {
        const size_t idx = (size_t) (layer - la.core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras_dev.size() && st.coda_loras_dev[idx].valid()) return &st.coda_loras_dev[idx];
        return nullptr;
    }
    return nullptr;
}

// ================================ CUDA KERNELS ================================

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// Grouped RMSNorm: x [n_tok, hc * n_embd] -> out [n_tok, hc * n_embd]
// Optional rms_out [n_tok, hc] stores sqrt(mean(x^2) + eps) per (tok, stream).
// Launch: grid(hc, n_tok), block(256)
__global__ void grouped_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, float* __restrict__ rms_out, int n_embd, int hc,
                                       float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float* yr = out + base;

    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

struct alignas(8) Half4 {
    __half2 lo;
    __half2 hi;
};
static_assert(sizeof(Half4) == 8 && alignof(Half4) == 8, "Half4 must be 64-bit aligned");

struct alignas(16) Half8 {
    __half2 h0;
    __half2 h1;
    __half2 h2;
    __half2 h3;
};
static_assert(sizeof(Half8) == 16 && alignof(Half8) == 16, "Half8 must be 128-bit aligned");

__device__ __forceinline__ float dot_smem_f32w(const float* __restrict__ s_tmp, const float* __restrict__ br,
                                               int rank) {
    float acc = 0.0f;
    if ((rank & 3) == 0 && (reinterpret_cast<uintptr_t>(br) & 15u) == 0) {
        const float4* br4 = reinterpret_cast<const float4*>(br);
        const int r4 = rank >> 2;
        for (int i = 0; i < r4; ++i) {
            const float4 bv = br4[i];
            const int base = i << 2;
            acc = fmaf(s_tmp[base + 0], bv.x, acc);
            acc = fmaf(s_tmp[base + 1], bv.y, acc);
            acc = fmaf(s_tmp[base + 2], bv.z, acc);
            acc = fmaf(s_tmp[base + 3], bv.w, acc);
        }
    } else {
        for (int r = 0; r < rank; ++r) {
            acc = fmaf(s_tmp[r], br[r], acc);
        }
    }
    return acc;
}

__device__ __forceinline__ float dot_smem_f16w(const float* __restrict__ s_tmp, const __half* __restrict__ br,
                                               int rank) {
    float acc = 0.0f;
    if ((rank & 7) == 0 && (reinterpret_cast<uintptr_t>(br) & 15u) == 0) {
        const Half8* br8 = reinterpret_cast<const Half8*>(br);
        const int r8 = rank >> 3;
        for (int i = 0; i < r8; ++i) {
            const Half8 bv = br8[i];
            const int base = i << 3;
            const float2 b0 = __half22float2(bv.h0);
            acc = fmaf(s_tmp[base + 0], b0.x, acc);
            acc = fmaf(s_tmp[base + 1], b0.y, acc);
            const float2 b1 = __half22float2(bv.h1);
            acc = fmaf(s_tmp[base + 2], b1.x, acc);
            acc = fmaf(s_tmp[base + 3], b1.y, acc);
            const float2 b2 = __half22float2(bv.h2);
            acc = fmaf(s_tmp[base + 4], b2.x, acc);
            acc = fmaf(s_tmp[base + 5], b2.y, acc);
            const float2 b3 = __half22float2(bv.h3);
            acc = fmaf(s_tmp[base + 6], b3.x, acc);
            acc = fmaf(s_tmp[base + 7], b3.y, acc);
        }
    } else if ((rank & 1) == 0 && (reinterpret_cast<uintptr_t>(br) & 3u) == 0) {
        const __half2* br2 = reinterpret_cast<const __half2*>(br);
        const int r2 = rank >> 1;
        for (int i = 0; i < r2; ++i) {
            const float2 bv = __half22float2(br2[i]);
            acc = fmaf(s_tmp[2 * i], bv.x, acc);
            acc = fmaf(s_tmp[2 * i + 1], bv.y, acc);
        }
    } else {
        for (int r = 0; r < rank; ++r) {
            acc = fmaf(s_tmp[r], __half2float(br[r]), acc);
        }
    }
    return acc;
}

// Project A (FP32 weights, 128-bit float4 vectorized): tmp[t, r] = sum_k x[t, k] * A[r, k]
// Launch: grid(rank, n_tok), block(256)
__global__ __launch_bounds__(256) void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld,
                                                              const float* __restrict__ a, float* __restrict__ tmp,
                                                              int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    if ((in_dim & 3) == 0 && ((reinterpret_cast<uintptr_t>(xr) | reinterpret_cast<uintptr_t>(ar)) & 15u) == 0) {
        const int n4 = in_dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* a4 = reinterpret_cast<const float4*>(ar);
        for (int k4 = tid; k4 < n4; k4 += blockDim.x) {
            const float4 xv = x4[k4];
            const float4 av = a4[k4];
            sum = fmaf(xv.x, av.x, sum);
            sum = fmaf(xv.y, av.y, sum);
            sum = fmaf(xv.z, av.z, sum);
            sum = fmaf(xv.w, av.w, sum);
        }
    } else {
        for (int k = tid; k < in_dim; k += blockDim.x) sum = fmaf(xr[k], ar[k], sum);
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

__global__ __launch_bounds__(256) void lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld,
                                                              const float* __restrict__ a, float* __restrict__ tmp,
                                                              int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const __half* xr = reinterpret_cast<const __half*>(x_f16) + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    if ((in_dim & 3) == 0 && (reinterpret_cast<uintptr_t>(xr) & 7u) == 0 &&
        (reinterpret_cast<uintptr_t>(ar) & 15u) == 0) {
        const int n4 = in_dim >> 2;
        const Half4* x4 = reinterpret_cast<const Half4*>(xr);
        const float4* a4 = reinterpret_cast<const float4*>(ar);
        for (int k4 = tid; k4 < n4; k4 += blockDim.x) {
            const Half4 xh = x4[k4];
            const float4 av = a4[k4];
            const float2 x0 = __half22float2(xh.lo);
            const float2 x1 = __half22float2(xh.hi);
            sum = fmaf(x0.x, av.x, sum);
            sum = fmaf(x0.y, av.y, sum);
            sum = fmaf(x1.x, av.z, sum);
            sum = fmaf(x1.y, av.w, sum);
        }
    } else {
        for (int k = tid; k < in_dim; k += blockDim.x) {
            sum = fmaf(__half2float(xr[k]), ar[k], sum);
        }
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project A over concatenated [ns, na] of width 2 * hc_dim (FP32 weights, 128-bit float4 vectorized)
// Launch: grid(rank, n_tok), block(256)
__global__ __launch_bounds__(256) void workspace_proj_a_kernel(const float* __restrict__ ns,
                                                               const float* __restrict__ na,
                                                               const float* __restrict__ entry_a,
                                                               float* __restrict__ tmp, int hc_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const float* ar0 = entry_a + (size_t) r * (size_t) (2 * hc_dim);
    const float* ar1 = ar0 + (size_t) hc_dim;
    float sum = 0.0f;
    if ((hc_dim & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(nsr) | reinterpret_cast<uintptr_t>(nar) | reinterpret_cast<uintptr_t>(ar0) |
          reinterpret_cast<uintptr_t>(ar1)) &
         15u) == 0) {
        const int n4 = hc_dim >> 2;
        const float4* ns4 = reinterpret_cast<const float4*>(nsr);
        const float4* na4 = reinterpret_cast<const float4*>(nar);
        const float4* a04 = reinterpret_cast<const float4*>(ar0);
        const float4* a14 = reinterpret_cast<const float4*>(ar1);
        for (int k4 = tid; k4 < n4; k4 += blockDim.x) {
            {
                const float4 xv = ns4[k4];
                const float4 av = a04[k4];
                sum = fmaf(xv.x, av.x, sum);
                sum = fmaf(xv.y, av.y, sum);
                sum = fmaf(xv.z, av.z, sum);
                sum = fmaf(xv.w, av.w, sum);
            }
            {
                const float4 xv = na4[k4];
                const float4 av = a14[k4];
                sum = fmaf(xv.x, av.x, sum);
                sum = fmaf(xv.y, av.y, sum);
                sum = fmaf(xv.z, av.z, sum);
                sum = fmaf(xv.w, av.w, sum);
            }
        }
    } else {
        for (int k = tid; k < hc_dim; k += blockDim.x) {
            sum = fmaf(nsr[k], ar0[k], fmaf(nar[k], ar1[k], sum));
        }
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r] (FP32 weights, float4 + smem broadcast)
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ __launch_bounds__(256) void lora_proj_b_add_kernel(const float* __restrict__ tmp,
                                                              const float* __restrict__ b_eff, float* __restrict__ y,
                                                              int y_ld, int out_dim, int rank) {
    __shared__ float s_tmp[kMaxRank];
    const int t = blockIdx.y;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    if (threadIdx.x < rank) s_tmp[threadIdx.x] = tr[threadIdx.x];
    __syncthreads();
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    const float acc = dot_smem_f32w(s_tmp, br, rank);
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// WorkspaceEntry combine (FP32 weights, float4 + smem broadcast):
//   s_hat[t, j] = ns[t, j] * rms_a[t, j / n_embd]
//   delta[t, j] = sum_r tmp[t, r] * entry_b[j, r]
//   R_out[t, j] = anchor[t, j] + gs_eff[j] * (s_hat - anchor[t, j]) + gm_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ __launch_bounds__(256) void workspace_combine_kernel(
    const float* __restrict__ anchor, const float* __restrict__ ns, const float* __restrict__ rms_a,
    const float* __restrict__ tmp, const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
    const float* __restrict__ gm_eff, float* __restrict__ R_out, int n_embd, int hc, int hc_dim, int rank) {
    __shared__ float s_tmp[kMaxRank];
    const int t = blockIdx.y;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    if (threadIdx.x < rank) s_tmp[threadIdx.x] = tr[threadIdx.x];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const float* br = entry_b + (size_t) j * (size_t) rank;
    const float delta = dot_smem_f32w(s_tmp, br, rank);
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}

// CrossPassMixer combine (FP32 weights, float4 + smem broadcast):
//   delta[t, j] = sum_r tmp[t, r] * mix_b[j, r]
//   R_out[t, j] = x[t, j] + dk_eff[j] * x[t, j] + g_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ __launch_bounds__(256) void mixer_combine_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                                            const float* __restrict__ mix_b,
                                                            const float* __restrict__ g_eff,
                                                            const float* __restrict__ dk_eff, float* __restrict__ R_out,
                                                            int hc_dim, int rank) {
    __shared__ float s_tmp[kMaxRank];
    const int t = blockIdx.y;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    if (threadIdx.x < rank) s_tmp[threadIdx.x] = tr[threadIdx.x];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    const float* br = mix_b + (size_t) j * (size_t) rank;
    const float delta = dot_smem_f32w(s_tmp, br, rank);
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// -------------------- Opt-in FP16-weight decode kernels (STRATA_LOOP_FP16=1) --------------------

// Project A (FP32 input, FP16 weights, 128-bit float4 + Half8 vectorized, FP32 accumulate)
// Launch: grid(rank, n_tok), block(256)
__global__ __launch_bounds__(256) void lora_proj_a_f32_fp16w_kernel(const float* __restrict__ x, int ld_x,
                                                                    const __half* __restrict__ a_h,
                                                                    float* __restrict__ tmp, int in_dim, int rank,
                                                                    int n_tok) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) ld_x;
    const __half* ar = a_h + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    if ((in_dim & 7) == 0 && ((reinterpret_cast<uintptr_t>(xr) | reinterpret_cast<uintptr_t>(ar)) & 15u) == 0) {
        const int n8 = in_dim >> 3;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const Half8* a8 = reinterpret_cast<const Half8*>(ar);
        for (int k8 = tid; k8 < n8; k8 += blockDim.x) {
            const Half8 av = a8[k8];
            {
                const float4 xv0 = x4[k8 * 2];
                const float2 a0 = __half22float2(av.h0);
                const float2 a1 = __half22float2(av.h1);
                sum = fmaf(xv0.x, a0.x, sum);
                sum = fmaf(xv0.y, a0.y, sum);
                sum = fmaf(xv0.z, a1.x, sum);
                sum = fmaf(xv0.w, a1.y, sum);
            }
            {
                const float4 xv1 = x4[k8 * 2 + 1];
                const float2 a2 = __half22float2(av.h2);
                const float2 a3 = __half22float2(av.h3);
                sum = fmaf(xv1.x, a2.x, sum);
                sum = fmaf(xv1.y, a2.y, sum);
                sum = fmaf(xv1.z, a3.x, sum);
                sum = fmaf(xv1.w, a3.y, sum);
            }
        }
    } else {
        for (int k = tid; k < in_dim; k += blockDim.x) {
            sum = fmaf(xr[k], __half2float(ar[k]), sum);
        }
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project A (FP16 input, FP16 weights, 128-bit Half8 vectorized, FP32 accumulate)
// Launch: grid(rank, n_tok), block(256)
__global__ __launch_bounds__(256) void lora_proj_a_f16_fp16w_kernel(const __half* __restrict__ x_h, int ld_x,
                                                                    const __half* __restrict__ a_h,
                                                                    float* __restrict__ tmp, int in_dim, int rank,
                                                                    int n_tok) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;
    const __half* xr = x_h + (size_t) t * (size_t) ld_x;
    const __half* ar = a_h + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    if ((in_dim & 7) == 0 && ((reinterpret_cast<uintptr_t>(xr) | reinterpret_cast<uintptr_t>(ar)) & 15u) == 0) {
        const int n8 = in_dim >> 3;
        const Half8* x8 = reinterpret_cast<const Half8*>(xr);
        const Half8* a8 = reinterpret_cast<const Half8*>(ar);
        for (int k8 = tid; k8 < n8; k8 += blockDim.x) {
            const Half8 xv = x8[k8];
            const Half8 av = a8[k8];
            const float2 x0 = __half22float2(xv.h0);
            const float2 a0 = __half22float2(av.h0);
            sum = fmaf(x0.x, a0.x, sum);
            sum = fmaf(x0.y, a0.y, sum);
            const float2 x1 = __half22float2(xv.h1);
            const float2 a1 = __half22float2(av.h1);
            sum = fmaf(x1.x, a1.x, sum);
            sum = fmaf(x1.y, a1.y, sum);
            const float2 x2 = __half22float2(xv.h2);
            const float2 a2 = __half22float2(av.h2);
            sum = fmaf(x2.x, a2.x, sum);
            sum = fmaf(x2.y, a2.y, sum);
            const float2 x3 = __half22float2(xv.h3);
            const float2 a3 = __half22float2(av.h3);
            sum = fmaf(x3.x, a3.x, sum);
            sum = fmaf(x3.y, a3.y, sum);
        }
    } else {
        for (int k = tid; k < in_dim; k += blockDim.x) {
            sum = fmaf(__half2float(xr[k]), __half2float(ar[k]), sum);
        }
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project A over concatenated [ns, na] (FP32 inputs, FP16 weights, 128-bit float4 + Half8, FP32 accumulate)
// Launch: grid(rank, n_tok), block(256)
__global__ __launch_bounds__(256) void workspace_proj_a_fp16w_kernel(const float* __restrict__ ns,
                                                                     const float* __restrict__ na,
                                                                     const __half* __restrict__ entry_a_h,
                                                                     float* __restrict__ tmp, int hc_dim, int rank,
                                                                     int n_tok) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const __half* ar0 = entry_a_h + (size_t) r * (size_t) (2 * hc_dim);
    const __half* ar1 = ar0 + (size_t) hc_dim;
    float sum = 0.0f;
    if ((hc_dim & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(nsr) | reinterpret_cast<uintptr_t>(nar) | reinterpret_cast<uintptr_t>(ar0) |
          reinterpret_cast<uintptr_t>(ar1)) &
         15u) == 0) {
        const int n8 = hc_dim >> 3;
        const float4* ns4 = reinterpret_cast<const float4*>(nsr);
        const float4* na4 = reinterpret_cast<const float4*>(nar);
        const Half8* a08 = reinterpret_cast<const Half8*>(ar0);
        const Half8* a18 = reinterpret_cast<const Half8*>(ar1);
        for (int k8 = tid; k8 < n8; k8 += blockDim.x) {
            {
                const Half8 av = a08[k8];
                const float4 xv0 = ns4[k8 * 2];
                const float2 a0 = __half22float2(av.h0);
                const float2 a1 = __half22float2(av.h1);
                sum = fmaf(xv0.x, a0.x, sum);
                sum = fmaf(xv0.y, a0.y, sum);
                sum = fmaf(xv0.z, a1.x, sum);
                sum = fmaf(xv0.w, a1.y, sum);
                const float4 xv1 = ns4[k8 * 2 + 1];
                const float2 a2 = __half22float2(av.h2);
                const float2 a3 = __half22float2(av.h3);
                sum = fmaf(xv1.x, a2.x, sum);
                sum = fmaf(xv1.y, a2.y, sum);
                sum = fmaf(xv1.z, a3.x, sum);
                sum = fmaf(xv1.w, a3.y, sum);
            }
            {
                const Half8 av = a18[k8];
                const float4 xv0 = na4[k8 * 2];
                const float2 a0 = __half22float2(av.h0);
                const float2 a1 = __half22float2(av.h1);
                sum = fmaf(xv0.x, a0.x, sum);
                sum = fmaf(xv0.y, a0.y, sum);
                sum = fmaf(xv0.z, a1.x, sum);
                sum = fmaf(xv0.w, a1.y, sum);
                const float4 xv1 = na4[k8 * 2 + 1];
                const float2 a2 = __half22float2(av.h2);
                const float2 a3 = __half22float2(av.h3);
                sum = fmaf(xv1.x, a2.x, sum);
                sum = fmaf(xv1.y, a2.y, sum);
                sum = fmaf(xv1.z, a3.x, sum);
                sum = fmaf(xv1.w, a3.y, sum);
            }
        }
    } else {
        for (int k = tid; k < hc_dim; k += blockDim.x) {
            sum = fmaf(nsr[k], __half2float(ar0[k]), fmaf(nar[k], __half2float(ar1[k]), sum));
        }
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project B and accumulate into out (FP16 weights, Half8/half2 + smem broadcast, FP32 accumulate)
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ __launch_bounds__(256) void lora_proj_b_add_fp16w_kernel(const float* __restrict__ tmp,
                                                                    const __half* __restrict__ b_h,
                                                                    float* __restrict__ out, int ld_out, int out_dim,
                                                                    int rank, int n_tok) {
    __shared__ float s_tmp[kMaxRank];
    const int t = blockIdx.y;
    if (t >= n_tok) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    if (threadIdx.x < rank) s_tmp[threadIdx.x] = tr[threadIdx.x];
    __syncthreads();
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    const __half* br = b_h + (size_t) o * (size_t) rank;
    const float acc = dot_smem_f16w(s_tmp, br, rank);
    out[(size_t) t * (size_t) ld_out + (size_t) o] += acc;
}

// WorkspaceEntry combine (FP16 entry_b, FP32 1D vectors, FP32 accumulate)
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ __launch_bounds__(256) void workspace_combine_fp16w_kernel(
    const float* __restrict__ anchor, const float* __restrict__ ns, const float* __restrict__ rms_a,
    const float* __restrict__ tmp, const __half* __restrict__ entry_b_h, const float* __restrict__ gs_eff,
    const float* __restrict__ gm_eff, float* __restrict__ R_out, int n_embd, int hc, int hc_dim, int rank, int n_tok) {
    __shared__ float s_tmp[kMaxRank];
    const int t = blockIdx.y;
    if (t >= n_tok) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    if (threadIdx.x < rank) s_tmp[threadIdx.x] = tr[threadIdx.x];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const __half* br = entry_b_h + (size_t) j * (size_t) rank;
    const float delta = dot_smem_f16w(s_tmp, br, rank);
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}

// CrossPassMixer combine (FP16 mix_b, FP32 1D vectors, FP32 accumulate)
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ __launch_bounds__(256) void mixer_combine_fp16w_kernel(
    const float* __restrict__ x, const float* __restrict__ tmp, const __half* __restrict__ mix_b_h,
    const float* __restrict__ g_eff, const float* __restrict__ dk_eff, float* __restrict__ R_out, int hc_dim, int rank,
    int n_tok) {
    __shared__ float s_tmp[kMaxRank];
    const int t = blockIdx.y;
    if (t >= n_tok) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    if (threadIdx.x < rank) s_tmp[threadIdx.x] = tr[threadIdx.x];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    const __half* br = mix_b_h + (size_t) j * (size_t) rank;
    const float delta = dot_smem_f16w(s_tmp, br, rank);
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// Elementwise FP16 -> FP32 row pack for cuBLAS FP32 prefill LoRA path
__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                       int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = __half2float(*reinterpret_cast<const __half*>(&src[(size_t) r * (size_t) src_ld + (size_t) c]));
}

// Elementwise FP32 -> FP16 row pack for cuBLAS FP16 prefill path
__global__ __launch_bounds__(256) void f32_to_f16_rows_kernel(const float* __restrict__ src, int src_ld,
                                                              __half* __restrict__ dst, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols) return;
    dst[(size_t) r * (size_t) cols + (size_t) c] = __float2half_rn(src[(size_t) r * (size_t) src_ld + (size_t) c]);
}

__global__ __launch_bounds__(256) void f32_to_f16_rows_vec4_kernel(const float* __restrict__ src, int src_ld,
                                                                   __half* __restrict__ dst, int cols) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int cols4 = cols >> 2;
    const int r = blockIdx.y;
    if (c4 >= cols4) return;
    const float4 v = reinterpret_cast<const float4*>(src + (size_t) r * (size_t) src_ld)[c4];
    Half4 out;
    out.lo = __floats2half2_rn(v.x, v.y);
    out.hi = __floats2half2_rn(v.z, v.w);
    reinterpret_cast<Half4*>(dst + (size_t) r * (size_t) cols)[c4] = out;
}

static inline void launch_f32_to_f16_rows(const float* src, int src_ld, __half* dst, int cols, int rows,
                                          cudaStream_t cs) {
    if ((cols & 3) == 0 && (src_ld & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
        const int cols4 = cols >> 2;
        f32_to_f16_rows_vec4_kernel<<<dim3((unsigned) ((cols4 + 255) / 256), (unsigned) rows), 256, 0, cs>>>(
            src, src_ld, dst, cols);
    } else {
        f32_to_f16_rows_kernel<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) rows), 256, 0, cs>>>(src, src_ld, dst,
                                                                                                       cols);
    }
}

static inline cublasStatus_t cublas_gemm_f16(cublasHandle_t blas, int m, int n, int k, const float* alpha,
                                             const void* a, int lda, const void* b, int ldb, const float* beta,
                                             void* c, cudaDataType_t c_type, int ldc) {
    cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, alpha, a, CUDA_R_16F, lda, b, CUDA_R_16F,
                                    ldb, beta, c, c_type, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (s != CUBLAS_STATUS_SUCCESS) {
        cudaGetLastError();
        // Multi-GPU cuBLAS 12 narrow-shape workaround (see src/prefill/gemm.cu Issue #1650).
        s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, alpha, a, CUDA_R_16F, lda, b, CUDA_R_16F, ldb, beta,
                         c, c_type, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_ALGO2);
    }
    return s;
}

// WorkspaceEntry elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void workspace_combine_delta_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                               const float* __restrict__ rms_a, const float* __restrict__ delta,
                                               const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                               float* __restrict__ R_out, int n_embd, int hc, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta[idx];
}

// CrossPassMixer elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void mixer_combine_delta_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                           const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                           float* __restrict__ R_out, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta[idx];
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
__global__ void gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                       float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                       int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                      float* __restrict__ R_out, float omega, int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    const float* rr = m_ref + base;
    float* yr = R_out + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// Per-token ratio-preserving LoopCD-Hidden (CUDA-graph safe: reads live omega_per_tok[t] from device memory).
// Tokens with omega == 0.0f exit immediately with R_out bit-identical to m_cur.
// Launch: grid(hc, n_tok), block(256)
__global__ __launch_bounds__(256) void loop_cd_hidden_per_tok_kernel(
    const float* __restrict__ m_cur, const float* __restrict__ m_ref, float* __restrict__ R_out,
    const float* __restrict__ omega_per_tok, int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float omega = omega_per_tok[t];
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    float* yr = R_out + base;
    if (omega == 0.0f) {
        if (yr != cr) {
            for (int i = tid; i < n_embd; i += blockDim.x) yr[i] = cr[i];
        }
        return;
    }
    const float* rr = m_ref + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors,
                        const std::string& pfx, LoopTarget target, float lora_alpha, int p_idx, int rem_idx,
                        bool per_pass, int max_slot, int tp_rank, int tp_world, LoopLoraDev& dst_dev,
                        LoopLoraPair& dst_pub, std::string& err) {
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() || itb == tensors.end()) return true;  // absent is normal (e.g. GDN vs QSA)
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
            itp->second.shape[1] == rank) {
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
        }
    }

    int eff_in_dim = in_dim;
    int eff_out_dim = out_dim;
    const std::vector<float>* a_upload = &ta.data;
    const std::vector<float>* b_upload = &b_eff;
    std::vector<float> a_sharded;
    std::vector<float> b_sharded;

    if (tp_world == 2) {
        switch (target) {
            case LoopTarget::kGdnQkv: {
                if (out_dim != 10240) {
                    err = "loop_adapter: TP=2 kGdnQkv expected out_dim=10240, got " + std::to_string(out_dim) +
                          " for " + pfx;
                    return false;
                }
                eff_out_dim = 5120;
                b_sharded.resize((size_t) eff_out_dim * (size_t) rank);
                for (int lc = 0; lc < 5120; ++lc) {
                    const int gc = tp2_global_conv_ch(tp_rank, lc);
                    std::memcpy(b_sharded.data() + (size_t) lc * (size_t) rank,
                                b_eff.data() + (size_t) gc * (size_t) rank, (size_t) rank * sizeof(float));
                }
                b_upload = &b_sharded;
                break;
            }
            case LoopTarget::kGdnZ: {
                if (out_dim != 6144) {
                    err = "loop_adapter: TP=2 kGdnZ expected out_dim=6144, got " + std::to_string(out_dim) + " for " +
                          pfx;
                    return false;
                }
                eff_out_dim = 3072;
                b_sharded.resize((size_t) eff_out_dim * (size_t) rank);
                for (int lv = 0; lv < 24; ++lv) {
                    const int gv = tp2_global_v_head(tp_rank, lv);
                    std::memcpy(b_sharded.data() + (size_t) (lv * 128) * (size_t) rank,
                                b_eff.data() + (size_t) (gv * 128) * (size_t) rank,
                                (size_t) 128 * (size_t) rank * sizeof(float));
                }
                b_upload = &b_sharded;
                break;
            }
            case LoopTarget::kGdnA:
            case LoopTarget::kGdnB: {
                if (out_dim != 48) {
                    err = "loop_adapter: TP=2 GDN a/b expected out_dim=48, got " + std::to_string(out_dim) + " for " +
                          pfx;
                    return false;
                }
                eff_out_dim = 24;
                b_sharded.resize((size_t) eff_out_dim * (size_t) rank);
                for (int lv = 0; lv < 24; ++lv) {
                    const int gv = tp2_global_v_head(tp_rank, lv);
                    std::memcpy(b_sharded.data() + (size_t) lv * (size_t) rank,
                                b_eff.data() + (size_t) gv * (size_t) rank, (size_t) rank * sizeof(float));
                }
                b_upload = &b_sharded;
                break;
            }
            case LoopTarget::kGdnOut: {
                if (in_dim != 6144) {
                    err = "loop_adapter: TP=2 kGdnOut expected in_dim=6144, got " + std::to_string(in_dim) + " for " +
                          pfx;
                    return false;
                }
                eff_in_dim = 3072;
                a_sharded.resize((size_t) rank * (size_t) eff_in_dim);
                for (int ri = 0; ri < rank; ++ri) {
                    const float* srow = ta.data.data() + (size_t) ri * (size_t) in_dim;
                    float* drow = a_sharded.data() + (size_t) ri * (size_t) eff_in_dim;
                    for (int lv = 0; lv < 24; ++lv) {
                        const int gv = tp2_global_v_head(tp_rank, lv);
                        std::memcpy(drow + (size_t) lv * 128, srow + (size_t) gv * 128, 128 * sizeof(float));
                    }
                }
                a_upload = &a_sharded;
                break;
            }
            case LoopTarget::kQsaQ:
            case LoopTarget::kQsaK:
            case LoopTarget::kQsaV:
            case LoopTarget::kShGate:
            case LoopTarget::kShUp: {
                if ((out_dim % 2) != 0) {
                    err = "loop_adapter: TP=2 column-sharded target expected even out_dim, got " +
                          std::to_string(out_dim) + " for " + pfx;
                    return false;
                }
                eff_out_dim = out_dim / 2;
                const size_t n_elems = (size_t) eff_out_dim * (size_t) rank;
                b_sharded.resize(n_elems);
                std::memcpy(b_sharded.data(), b_eff.data() + (size_t) tp_rank * n_elems, n_elems * sizeof(float));
                b_upload = &b_sharded;
                break;
            }
            case LoopTarget::kQsaO:
            case LoopTarget::kShDown: {
                if ((in_dim % 2) != 0) {
                    err = "loop_adapter: TP=2 row-sharded target expected even in_dim, got " +
                          std::to_string(in_dim) + " for " + pfx;
                    return false;
                }
                eff_in_dim = in_dim / 2;
                a_sharded.resize((size_t) rank * (size_t) eff_in_dim);
                for (int ri = 0; ri < rank; ++ri) {
                    std::memcpy(a_sharded.data() + (size_t) ri * (size_t) eff_in_dim,
                                ta.data.data() + (size_t) ri * (size_t) in_dim + (size_t) tp_rank * (size_t) eff_in_dim,
                                (size_t) eff_in_dim * sizeof(float));
                }
                a_upload = &a_sharded;
                break;
            }
            case LoopTarget::kMoeGate:
            default:
                // Replicated verbatim on both ranks
                break;
        }
    }

    if (st.use_fp16) {
        dst_dev.a = nullptr;
        dst_dev.b_eff = nullptr;
        dst_dev.a_h = st.upload_f16(*a_upload, err);
        if (!dst_dev.a_h) return false;
        dst_dev.b_eff_h = st.upload_f16(*b_upload, err);
        if (!dst_dev.b_eff_h) return false;
    } else {
        dst_dev.a_h = nullptr;
        dst_dev.b_eff_h = nullptr;
        dst_dev.a = st.upload_f32(*a_upload, err);
        if (!dst_dev.a) return false;
        dst_dev.b_eff = st.upload_f32(*b_upload, err);
        if (!dst_dev.b_eff) return false;
    }
    dst_dev.in_dim = eff_in_dim;
    dst_dev.out_dim = eff_out_dim;
    dst_dev.rank = rank;

    dst_pub.a = dst_dev.a;
    dst_pub.b_eff = dst_dev.b_eff;
    dst_pub.in_dim = eff_in_dim;
    dst_pub.out_dim = eff_out_dim;
    dst_pub.rank = rank;
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     bool per_pass_cond, bool use_fp16, int tp_rank, int tp_world, std::string& err) {
    st.reset();
    st.device = dev;
    st.use_fp16 = use_fp16;

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (shared norm_s, norm_a, entry_a, entry_b + per-pass gs_eff, gm_eff; replicated verbatim)
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "loop_adapter: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        if (cfg.entry_rank <= 0 || cfg.entry_rank > kMaxRank) {
            err = "loop_adapter: unsupported workspace_entry rank " + std::to_string(cfg.entry_rank);
            st.reset();
            return false;
        }
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.upload_f32(na_w->data, err);
        if (st.use_fp16) {
            st.we.entry_a_h = st.upload_f16(ea->data, err);
            st.we.entry_b_h = st.upload_f16(eb->data, err);
            if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a_h || !st.we.entry_b_h) {
                st.reset();
                return false;
            }
        } else {
            st.we.entry_a = st.upload_f32(ea->data, err);
            st.we.entry_b = st.upload_f32(eb->data, err);
            if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) {
                st.reset();
                return false;
            }
        }
        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            st.we.gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
            st.we.gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
            if (!st.we.gs_eff[(size_t) p_idx] || !st.we.gm_eff[(size_t) p_idx]) {
                st.reset();
                return false;
            }
        }
    }

    // 2. CrossPassMixers [core_len] (replicated verbatim)
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        if ((int64_t) nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        if (cfg.mixer_rank <= 0 || cfg.mixer_rank > kMaxRank) {
            err = "loop_adapter: unsupported mixer rank " + std::to_string(cfg.mixer_rank);
            st.reset();
            return false;
        }
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(nw->data, err);
        if (st.use_fp16) {
            mx.mix_a_h = st.upload_f16(ma->data, err);
            mx.mix_b_h = st.upload_f16(mb->data, err);
            if (!mx.norm_w || !mx.mix_a_h || !mx.mix_b_h) { st.reset(); return false; }
        } else {
            mx.mix_a = st.upload_f32(ma->data, err);
            mx.mix_b = st.upload_f32(mb->data, err);
            if (!mx.norm_w || !mx.mix_a || !mx.mix_b) { st.reset(); return false; }
        }
        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                it_dr != tensors.end()) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            mx.g_eff[(size_t) p_idx] = st.upload_f32(gv, err);
            mx.dk_eff[(size_t) p_idx] = st.upload_f32(dv, err);
            if (!mx.g_eff[(size_t) p_idx] || !mx.dk_eff[(size_t) p_idx]) { st.reset(); return false; }
        }
    }

    // 3. Core per-pass LoRAs
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const size_t n_core_slots = (size_t) extra_p * (size_t) core_len * n_tgt;
    st.core_loras.resize(n_core_slots);
    st.core_loras_dev.resize(n_core_slots);
    int total_hooks = 0;
    int max_in_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
                const LoopTarget tgt = (LoopTarget) t;
                const size_t slot = ((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t;
                LoopLoraDev& dst_dev = st.core_loras_dev[slot];
                LoopLoraPair& dst_pub = st.core_loras[slot];
                if (!upload_folded_lora(st, tensors, lpfx + target_suffix(tgt), tgt, cfg.lora_alpha, p_idx, rem_idx,
                                        per_pass_cond, max_slot, tp_rank, tp_world, dst_dev, dst_pub, err)) {
                    st.reset();
                    return false;
                }
                if (dst_dev.valid()) {
                    ++total_hooks;
                    if (dst_dev.in_dim > max_in_dim) max_in_dim = dst_dev.in_dim;
                }
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    const size_t n_coda_slots = (size_t) cfg.coda_lora_layers * n_tgt;
    st.coda_loras.resize(n_coda_slots);
    st.coda_loras_dev.resize(n_coda_slots);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            const LoopTarget tgt = (LoopTarget) t;
            const size_t slot = (size_t) j * n_tgt + (size_t) t;
            LoopLoraDev& dst_dev = st.coda_loras_dev[slot];
            LoopLoraPair& dst_pub = st.coda_loras[slot];
            if (!upload_folded_lora(st, tensors, cpfx + target_suffix(tgt), tgt, cfg.lora_alpha, -1, -1, false,
                                    max_slot, tp_rank, tp_world, dst_dev, dst_pub, err)) {
                st.reset();
                return false;
            }
            if (dst_dev.valid()) {
                ++total_hooks;
                if (dst_dev.in_dim > max_in_dim) max_in_dim = dst_dev.in_dim;
            }
        }
    }

    // 5. Fixed scratch buffers + cuBLAS handle for fast batched prefill
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_ws_ns = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_na = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    if (st.use_fp16) {
        const int max_stage_dim = std::max(max_in_dim, (int) cfg.hc_dim);
        st.max_stage_dim = max_stage_dim;
        st.d_x_f16 = static_cast<__half*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_stage_dim * sizeof(__half), err));
        st.d_lora_tmp_h = static_cast<__half*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(__half), err));
        st.d_sh_lora_tmp_h = static_cast<__half*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(__half), err));
        if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_lora_tmp_h || !st.d_sh_lora_tmp_h || !st.d_x_f16 ||
            !st.d_ws_ns || !st.d_ws_na || !st.d_ws_rms) {
            st.reset();
            return false;
        }
    } else {
        st.max_f16_in_dim = max_in_dim;
        st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
        if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp || !st.d_ws_ns || !st.d_ws_na || !st.d_ws_rms) {
            st.reset();
            return false;
        }
    }
    if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
        st.blas = nullptr;  // graceful fallback to custom kernels
    }

    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

}  // namespace

const LoopAdapter& loop_adapter() { return g_pub; }

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!loaded()) return nullptr;
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) * (size_t) LoopTarget::kCount +
            (size_t) ti;
        if (idx < st.core_loras_dev.size() && st.core_loras_dev[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras_dev.size() && st.coda_loras_dev[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

void loop_adapter_free() {
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
}

bool loop_adapter_load(const std::string& path, int num_passes, float cd_omega, int64_t n_layers,
                       int64_t n_embd, int64_t hc, std::string& summary, std::string& err,
                       int tp_rank, int tp_world,
                       bool cd_thinking, int32_t think_start_id, int32_t think_end_id) {
    loop_adapter_free();
    if (num_passes < 2) {
        err = "loop_adapter: --loop-passes must be >= 2 (got " + std::to_string(num_passes) + ")";
        return false;
    }
    if (num_passes > 8) {
        err = "loop_adapter: --loop-passes > 8 is not supported";
        return false;
    }
    if (!std::isfinite(cd_omega)) {
        err = "loop_adapter: --loop-cd-omega must be finite";
        return false;
    }
    if (cd_thinking && (think_start_id < 0 || think_end_id < 0 || think_start_id == think_end_id)) {
        err = "loop_adapter: --loop-cd-think-ids requires two distinct non-negative token IDs";
        return false;
    }
    if (tp_world != 1 && tp_world != 2) {
        err = "loop_adapter: unsupported tp_world=" + std::to_string(tp_world) + " (supported: 1, 2)";
        return false;
    }
    if (tp_rank < 0 || tp_rank >= tp_world) {
        err = "loop_adapter: invalid tp_rank=" + std::to_string(tp_rank) + " for tp_world=" +
              std::to_string(tp_world);
        return false;
    }

    LoopAdapter cfg;
    cfg.num_passes = num_passes;
    cfg.cd_omega = cd_omega;
    cfg.cd_thinking = cd_thinking;
    cfg.think_start_id = think_start_id;
    cfg.think_end_id = think_end_id;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.hc = hc;
    cfg.hc_dim = n_embd * hc;
    cfg.ckpt_path = path;
    bool per_pass_cond = true;

    // Try sidecar JSON (<stem>.json) for core_start, core_end, coda_lora_layers, lora_alpha, t_max, mode.
    {
        std::string jpath = path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) jpath.replace(dot, 12, ".json");
        std::ifstream jf(jpath);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            JsonVal jroot;
            if (parse_json(jtxt, jroot) && jroot.type == JsonVal::kObj) {
                auto get_int = [&](const char* k, int& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kNum) dst = (int) it->second.num;
                };
                auto get_flt = [&](const char* k, float& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kNum) dst = (float) it->second.num;
                };
                auto get_bool = [&](const char* k, bool& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kBool) dst = it->second.b;
                };
                auto get_str = [&](const char* k, std::string& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kStr) dst = it->second.str;
                };
                get_int("core_start", cfg.core_start);
                get_int("core_end", cfg.core_end);
                get_int("coda_lora_layers", cfg.coda_lora_layers);
                get_int("t_max", cfg.t_max);
                get_flt("lora_alpha", cfg.lora_alpha);
                get_bool("per_pass_conditioning", per_pass_cond);
                get_str("mode", cfg.mode);
            }
        }
    }

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(n_layers);
        return false;
    }
    if (cfg.mode != "gated_workspace") {
        err = "loop_adapter: only mode='gated_workspace' is currently implemented (got '" + cfg.mode + "')";
        return false;
    }

    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(path, tensors, err)) return false;

    const bool use_fp16 = loop_use_fp16();
    const int dev = current_dev();
    if (!upload_to_store(g_stores[dev], dev, tensors, cfg, per_pass_cond, use_fp16, tp_rank, tp_world, err)) {
        return false;
    }

    cfg.is_loaded = true;
    g_pub = cfg;
    g_per_pass_cond = per_pass_cond;
    g_use_fp16 = use_fp16;

    const double vram_mib = (double) g_stores[dev].total_vram_bytes / (1024.0 * 1024.0);
    const char* w_str = use_fp16 ? "fp16" : "fp32";
    char cd_think_buf[64] = "";
    if (cfg.cd_thinking) {
        std::snprintf(cd_think_buf, sizeof cd_think_buf, " cd_thinking=1(%d,%d)",
                      (int) cfg.think_start_id, (int) cfg.think_end_id);
    }
    char buf[384];
    if (tp_world > 1) {
        std::snprintf(buf, sizeof buf,
                      "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f%s tp=%d w=%s vram=%.1fMiB",
                      cfg.num_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks,
                      cfg.mode.c_str(), cfg.cd_omega, cd_think_buf, tp_world, w_str, vram_mib);
    } else {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f%s w=%s vram=%.1fMiB",
                      cfg.num_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks,
                      cfg.mode.c_str(), cfg.cd_omega, cd_think_buf, w_str, vram_mib);
    }
    summary = buf;
    return true;
}

bool loop_adapter_replicate(std::string& err, int tp_rank, int tp_world) {
    if (!g_pub.loaded()) return true;
    if (tp_world != 1 && tp_world != 2) {
        err = "loop_adapter_replicate: unsupported tp_world=" + std::to_string(tp_world) + " (supported: 1, 2)";
        return false;
    }
    if (tp_rank < 0 || tp_rank >= tp_world) {
        err = "loop_adapter_replicate: invalid tp_rank=" + std::to_string(tp_rank) + " for tp_world=" +
              std::to_string(tp_world);
        return false;
    }
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    LoopAdapter cfg_copy = g_pub;
    return upload_to_store(g_stores[dev], dev, tensors, cfg_copy, g_per_pass_cond, g_use_fp16, tp_rank, tp_world, err);
}

int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) != (I - 1)) ++n_core_gdn;
    }
    return n_core_gdn * (int64_t) la.extra_passes();
}

int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) == (I - 1)) ++n_core_qsa;
    }
    return n_core_qsa * (int64_t) la.extra_passes();
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi,
                                          bool bypass) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    const LoopAdapter& la = g_pub;
    std::vector<LoopStep> out;
    if (!la.loaded() || bypass) {
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Extra slots in SessionState immediately follow this stage's base range [ord0, ord0 + base_range).
    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1)) s.qsa_slot = next_extra_qsa++;
                else s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    // Mark materialization and pending FFN write flags consistently across all step boundaries
    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}

bool loop_split_cyclic(const std::vector<int64_t>& stage_begin) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return false;
    for (size_t i = 1; i < stage_begin.size(); ++i)
        if (stage_begin[i] > la.core_start && stage_begin[i] < la.core_end) return true;
    return false;
}

std::vector<LoopVisit> build_loop_itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin) {
    std::vector<LoopVisit> visits;
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || stage_begin.empty() || stage_begin[0] != 0) return visits;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t A = la.core_start, B = la.core_end;
    const int P = la.num_passes;
    const int S = (int) stage_begin.size();
    auto is_q = [&](int64_t l) { return (l % I) == (I - 1); };
    auto owner_of = [&](int64_t l) {
        int o = 0;
        while (o + 1 < S && l >= stage_begin[(size_t) o + 1]) ++o;
        return o;
    };
    auto stage_end = [&](int o) { return o + 1 < S ? stage_begin[(size_t) o + 1] : n_layers; };
    auto F = [&](bool q, int64_t x) { return q ? x / I : x - x / I; };   // layers of the type in [0, x)
    // per owner and type: the core layers it holds (h) and each one's rank (r)
    std::vector<int64_t> rank((size_t) n_layers, 0), h_g((size_t) S, 0), h_q((size_t) S, 0);
    for (int64_t l = A; l < B; ++l) {
        const int o = owner_of(l);
        rank[(size_t) l] = is_q(l) ? h_q[(size_t) o]++ : h_g[(size_t) o]++;
    }
    auto base_step = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if (is_q(l)) s.qsa_slot = F(true, l);
        else s.gdn_slot = F(false, l);
        return s;
    };
    std::vector<LoopStep> order;
    for (int64_t l = 0; l < B; ++l) order.push_back(base_step(l));
    for (int p = 1; p < P; ++p)
        for (int64_t l = A; l < B; ++l) {
            const int o = owner_of(l);
            const bool q = is_q(l);
            LoopStep s;
            s.layer = l;
            s.pass = p;
            s.core_step = (int) (l - A);
            const int64_t slot = F(q, stage_end(o)) + (int64_t) (p - 1) * (q ? h_q[(size_t) o] : h_g[(size_t) o]) + rank[(size_t) l];
            if (q) s.qsa_slot = slot;
            else s.gdn_slot = slot;
            s.run_workspace_entry = l == A;
            s.run_cross_pass_mixer = true;
            order.push_back(s);
        }
    for (int64_t l = B; l < n_layers; ++l) order.push_back(base_step(l));
    // the anchor is the core's materialized input on pass 0, kept by the core's first owner
    if (A > 0 && owner_of(A - 1) == owner_of(A)) order[(size_t) A - 1].save_anchor_after = true;
    else order[(size_t) A].save_anchor_before = true;
    for (LoopStep& s : order)
        if (s.layer == B - 1) s.save_mprev_after = true;   // every pass: the next pass's m_prev, and LoopCD on the last
    // coalesce consecutive steps of one owner
    for (const LoopStep& s : order) {
        const int o = owner_of(s.layer);
        if (visits.empty() || visits.back().owner != o) {
            visits.emplace_back();
            visits.back().owner = o;
        }
        visits.back().steps.push_back(s);
    }
    const int last_core_owner = owner_of(B - 1);
    std::vector<bool> seen((size_t) S, false);
    for (size_t j = 0; j < visits.size(); ++j) {
        LoopVisit& v = visits[j];
        v.embed = j == 0;
        v.head = j + 1 == visits.size();
        v.owner_first = !seen[(size_t) v.owner];
        seen[(size_t) v.owner] = true;
        const LoopStep& first = v.steps.front();
        if (first.pass >= 1) {
            if (first.run_workspace_entry) v.mprev_in = 1;
            else if (v.owner != last_core_owner) {
                v.mprev_in = 2;
                visits[j - 1].mprev_out = true;
            }
        }
        for (const LoopStep& s : v.steps) v.ple = v.ple || (s.layer == 1 && s.pass == 0);
        for (size_t i = 0; i < v.steps.size(); ++i) {
            LoopStep& cur = v.steps[i];
            const bool next_needs_r = i + 1 < v.steps.size() &&
                                      (v.steps[i + 1].run_workspace_entry || v.steps[i + 1].run_cross_pass_mixer ||
                                       v.steps[i + 1].save_anchor_before);
            const bool exit = i + 1 == v.steps.size() && !v.head;
            cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || exit || cur.save_anchor_after ||
                                    cur.save_mprev_after || next_needs_r;
            cur.pending_before = i > 0 && !v.steps[i - 1].materialize_after;
        }
    }
    std::fill(seen.begin(), seen.end(), false);
    for (size_t j = visits.size(); j-- > 0;) {
        visits[j].owner_last = !seen[(size_t) visits[j].owner];
        seen[(size_t) visits[j].owner] = true;
    }
    return visits;
}

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.entry_rank;
    const bool fp16 = st.use_fp16;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr &&
                           (!fp16 || (st.d_x_f16 != nullptr && st.d_lora_tmp_h != nullptr && hc_dim <= st.max_stage_dim)));
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            s_ptr, st.we.norm_s_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.we.norm_a_w, st.d_ws_na, st.d_ws_rms, n_embd, hc, kRmsEps);
        if (fp16) {
            if (use_blas) {
                launch_f32_to_f16_rows(st.d_ws_ns, hc_dim, st.d_x_f16, hc_dim, nt, cs);
                cublasStatus_t s1 = cublas_gemm_f16(st.blas, rank, nt, hc_dim, &one, st.we.entry_a_h, 2 * hc_dim,
                                                    st.d_x_f16, hc_dim, &zero, st.d_lora_tmp, CUDA_R_32F, rank);
                cublasStatus_t s2 = s1;
                if (s1 == CUBLAS_STATUS_SUCCESS) {
                    launch_f32_to_f16_rows(st.d_ws_na, hc_dim, st.d_x_f16, hc_dim, nt, cs);
                    s2 = cublas_gemm_f16(st.blas, rank, nt, hc_dim, &one, st.we.entry_a_h + hc_dim, 2 * hc_dim,
                                         st.d_x_f16, hc_dim, &one, st.d_lora_tmp, CUDA_R_32F, rank);
                }
                if (s1 == CUBLAS_STATUS_SUCCESS && s2 == CUBLAS_STATUS_SUCCESS) {
                    launch_f32_to_f16_rows(st.d_lora_tmp, rank, st.d_lora_tmp_h, rank, nt, cs);
                    cublasStatus_t s3 = cublas_gemm_f16(st.blas, hc_dim, nt, rank, &one, st.we.entry_b_h, rank,
                                                        st.d_lora_tmp_h, rank, &zero, st.d_ws_na, CUDA_R_32F, hc_dim);
                    if (s3 == CUBLAS_STATUS_SUCCESS) {
                        workspace_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0,
                                                         cs>>>(a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na,
                                                               st.we.gs_eff[(size_t) pass_idx],
                                                               st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc,
                                                               hc_dim);
                    } else {
                        workspace_combine_fp16w_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0,
                                                         cs>>>(a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp,
                                                               st.we.entry_b_h, st.we.gs_eff[(size_t) pass_idx],
                                                               st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc,
                                                               hc_dim, rank, nt);
                    }
                } else {
                    workspace_proj_a_fp16w_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                        st.d_ws_ns, st.d_ws_na, st.we.entry_a_h, st.d_lora_tmp, hc_dim, rank, nt);
                    workspace_combine_fp16w_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0,
                                                     cs>>>(a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp,
                                                           st.we.entry_b_h, st.we.gs_eff[(size_t) pass_idx],
                                                           st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim,
                                                           rank, nt);
                }
            } else {
                workspace_proj_a_fp16w_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                    st.d_ws_ns, st.d_ws_na, st.we.entry_a_h, st.d_lora_tmp, hc_dim, rank, nt);
                workspace_combine_fp16w_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp, st.we.entry_b_h, st.we.gs_eff[(size_t) pass_idx],
                    st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim, rank, nt);
            }
        } else {
            if (use_blas) {
                // entry_a is [rank, 2*hc_dim] row-major; split into A_left and A_right with lda = 2*hc_dim
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a, 2 * hc_dim,
                            st.d_ws_ns, hc_dim, &zero, st.d_lora_tmp, rank);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a + hc_dim,
                            2 * hc_dim, st.d_ws_na, hc_dim, &one, st.d_lora_tmp, rank);
                // Reuse st.d_ws_na as delta [nt, hc_dim] = tmp @ entry_b^T
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, st.we.entry_b, rank,
                            st.d_lora_tmp, rank, &zero, st.d_ws_na, hc_dim);
                workspace_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx],
                    st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
            } else {
                workspace_proj_a_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                    st.d_ws_ns, st.d_ws_na, st.we.entry_a, st.d_lora_tmp, hc_dim, rank);
                workspace_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp, st.we.entry_b, st.we.gs_eff[(size_t) pass_idx],
                    st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim, rank);
            }
        }
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto& mx = st.mixers[(size_t) core_step];
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.mixer_rank;
    const bool fp16 = st.use_fp16;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr &&
                           (!fp16 || (st.d_x_f16 != nullptr && st.d_lora_tmp_h != nullptr && hc_dim <= st.max_stage_dim)));
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            mp_ptr, mx.norm_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        if (fp16) {
            if (use_blas) {
                launch_f32_to_f16_rows(st.d_ws_ns, hc_dim, st.d_x_f16, hc_dim, nt, cs);
                cublasStatus_t s1 = cublas_gemm_f16(st.blas, rank, nt, hc_dim, &one, mx.mix_a_h, hc_dim, st.d_x_f16,
                                                    hc_dim, &zero, st.d_lora_tmp_h, CUDA_R_16F, rank);
                cublasStatus_t s2 = s1;
                if (s1 == CUBLAS_STATUS_SUCCESS) {
                    s2 = cublas_gemm_f16(st.blas, hc_dim, nt, rank, &one, mx.mix_b_h, rank, st.d_lora_tmp_h, rank,
                                         &zero, st.d_ws_na, CUDA_R_32F, hc_dim);
                }
                if (s2 == CUBLAS_STATUS_SUCCESS) {
                    mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                        x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
                } else {
                    lora_proj_a_f32_fp16w_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                        st.d_ws_ns, hc_dim, mx.mix_a_h, st.d_lora_tmp, hc_dim, rank, nt);
                    mixer_combine_fp16w_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                        x_ptr, st.d_lora_tmp, mx.mix_b_h, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx],
                        o_ptr, hc_dim, rank, nt);
                }
            } else {
                lora_proj_a_f32_fp16w_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                    st.d_ws_ns, hc_dim, mx.mix_a_h, st.d_lora_tmp, hc_dim, rank, nt);
                mixer_combine_fp16w_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_lora_tmp, mx.mix_b_h, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                    hc_dim, rank, nt);
            }
        } else {
            if (use_blas) {
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, st.d_ws_ns,
                            hc_dim, &zero, st.d_lora_tmp, rank);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, st.d_lora_tmp,
                            rank, &zero, st.d_ws_na, hc_dim);
                mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
            } else {
                lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                    st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
                mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                    hc_dim, rank);
            }
        }
    }
}

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream) {
    if (n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    const LoopLoraDev* lp = lookup_lora_dev(g_pub, st, pass, layer, target);
    if (!lp) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    __half* tmp_h = is_sh ? st.d_sh_lora_tmp_h : st.d_lora_tmp_h;
    const bool fp16 = lp->is_fp16();
    // Note: verify decode runs on a side stream (n_tok <= 16) and under CUDA Graph capture; prefill is single-stream.
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr &&
                           (!fp16 || (st.d_x_f16 != nullptr && tmp_h != nullptr && lp->in_dim <= st.max_stage_dim)));
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (fp16) {
            if (use_blas) {
                launch_f32_to_f16_rows(xp, x_ld, st.d_x_f16, lp->in_dim, nt, cs);
                cublasStatus_t s1 = cublas_gemm_f16(st.blas, lp->rank, nt, lp->in_dim, &one, lp->a_h, lp->in_dim,
                                                    st.d_x_f16, lp->in_dim, &zero, tmp_h, CUDA_R_16F, lp->rank);
                cublasStatus_t s2 = s1;
                if (s1 == CUBLAS_STATUS_SUCCESS) {
                    s2 = cublas_gemm_f16(st.blas, lp->out_dim, nt, lp->rank, &one, lp->b_eff_h, lp->rank, tmp_h,
                                         lp->rank, &one, yp, CUDA_R_32F, y_ld);
                }
                if (s2 != CUBLAS_STATUS_SUCCESS) {
                    lora_proj_a_f32_fp16w_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(
                        xp, x_ld, lp->a_h, tmp, lp->in_dim, lp->rank, nt);
                    lora_proj_b_add_fp16w_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0,
                                                   cs>>>(tmp, lp->b_eff_h, yp, y_ld, lp->out_dim, lp->rank, nt);
                }
            } else {
                lora_proj_a_f32_fp16w_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(
                    xp, x_ld, lp->a_h, tmp, lp->in_dim, lp->rank, nt);
                lora_proj_b_add_fp16w_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0,
                                               cs>>>(tmp, lp->b_eff_h, yp, y_ld, lp->out_dim, lp->rank, nt);
            }
        } else {
            if (use_blas) {
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp,
                            x_ld, &zero, tmp, lp->rank);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank,
                            tmp, lp->rank, &one, yp, y_ld);
            } else {
                lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                                 lp->in_dim, lp->rank);
                lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
            }
        }
    }
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream) {
    if (n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    const LoopLoraDev* lp = lookup_lora_dev(g_pub, st, pass, layer, target);
    if (!lp) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    __half* tmp_h = is_sh ? st.d_sh_lora_tmp_h : st.d_lora_tmp_h;
    const bool fp16 = lp->is_fp16();
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr &&
                           (fp16 ? (tmp_h != nullptr) : (st.d_f16_tmp != nullptr && lp->in_dim <= st.max_f16_in_dim)));
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (fp16) {
            const __half* xp_h = reinterpret_cast<const __half*>(xp);
            if (use_blas) {
                cublasStatus_t s1 = cublas_gemm_f16(st.blas, lp->rank, nt, lp->in_dim, &one, lp->a_h, lp->in_dim, xp_h,
                                                    x_ld, &zero, tmp_h, CUDA_R_16F, lp->rank);
                cublasStatus_t s2 = s1;
                if (s1 == CUBLAS_STATUS_SUCCESS) {
                    s2 = cublas_gemm_f16(st.blas, lp->out_dim, nt, lp->rank, &one, lp->b_eff_h, lp->rank, tmp_h,
                                         lp->rank, &one, yp, CUDA_R_32F, y_ld);
                }
                if (s2 != CUBLAS_STATUS_SUCCESS) {
                    lora_proj_a_f16_fp16w_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(
                        xp_h, x_ld, lp->a_h, tmp, lp->in_dim, lp->rank, nt);
                    lora_proj_b_add_fp16w_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0,
                                                   cs>>>(tmp, lp->b_eff_h, yp, y_ld, lp->out_dim, lp->rank, nt);
                }
            } else {
                lora_proj_a_f16_fp16w_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(
                    xp_h, x_ld, lp->a_h, tmp, lp->in_dim, lp->rank, nt);
                lora_proj_b_add_fp16w_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0,
                                               cs>>>(tmp, lp->b_eff_h, yp, y_ld, lp->out_dim, lp->rank, nt);
            }
        } else {
            if (use_blas) {
                const size_t total = (size_t) nt * (size_t) lp->in_dim;
                f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, st.d_f16_tmp,
                                                                                         lp->in_dim, nt);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim,
                            st.d_f16_tmp, lp->in_dim, &zero, tmp, lp->rank);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank,
                            tmp, lp->rank, &one, yp, y_ld);
            } else {
                lora_proj_a_f16_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                                 lp->in_dim, lp->rank);
                lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
            }
        }
    }
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || omega == 0.0f || n_tok <= 0) return;
    loop_cd_hidden_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        m_cur, m_ref, R_out, omega, (int) la.n_embd, (int) la.hc);
}

void loop_cd_hidden_per_tok(const float* m_cur, const float* m_ref, float* R_out, const float* omega_per_tok,
                            int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || omega_per_tok == nullptr || n_tok <= 0) return;
    loop_cd_hidden_per_tok_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0,
                                    static_cast<cudaStream_t>(stream)>>>(m_cur, m_ref, R_out, omega_per_tok,
                                                                         (int) la.n_embd, (int) la.hc);
}

}  // namespace strata::kernels
