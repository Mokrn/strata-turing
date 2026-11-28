import sys
p = "/data/strata-ampere/src/program/generate.cpp"
src = open(p).read()

def rep(old, new, tag):
    global src
    n = src.count(old)
    if n != 1:
        print(f"FAIL {tag}: anchor count={n}")
        sys.exit(1)
    src = src.replace(old, new, 1)
    print(f"OK {tag}")

# A) struct member
rep("""        std::vector<int32_t> host_res;
        int32_t* d_res = nullptr;
        strata::core::Verifier ver;""",
"""        std::vector<int32_t> host_res;
        int32_t* d_res = nullptr;
        int32_t* mrope = nullptr;                              ///< --vision: the image-position table on its device
        strata::core::Verifier ver;""", "A-struct-member")

# B) peer mrope table alloc
rep("""            std::fprintf(stderr, "strata generate: TP2 CUDA1 session_init failed\\n");
            return 1;
        }
        if (!o.ple_gguf.empty()) {""",
"""            std::fprintf(stderr, "strata generate: TP2 CUDA1 session_init failed\\n");
            return 1;
        }
        // --vision: the TP2 peer runs every layer too, so it needs its own image-position table (the layer-split
        // stages each got one; without this the peer's rope kernels read the identity and an image decodes wrong).
        if (o.vision) {
            if (cudaMalloc(&tp1->mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpy(tp1->mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fprintf(stderr, "strata generate: TP2 CUDA1: the image position table failed\\n");
                return 1;
            }
            strata::kernels::mrope_table_set(tp1->mrope);
        }
        if (!o.ple_gguf.empty()) {""", "B-peer-mrope-alloc")

# C) mrope re-upload on late image
rep("""                        ok = ok && cudaMemcpy(st->mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                              cudaMemcpyHostToDevice) == cudaSuccess;
                    }
                    return ok;""",
"""                        ok = ok && cudaMemcpy(st->mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                              cudaMemcpyHostToDevice) == cudaSuccess;
                    }
                    if (tp2_on && tp1 != nullptr && tp1->mrope != nullptr) {
                        const strata::core::OnDevice on(tp1->dev);
                        cudaDeviceSynchronize();
                        ok = ok && cudaMemcpy(tp1->mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                              cudaMemcpyHostToDevice) == cudaSuccess;
                    }
                    return ok;""", "C-mrope-reupload")

# D) peer prefill embd_rows
rep("""            sp.embd_rows = geni ? row_ptr.data() : nullptr;
            if (n + max_new + 8 > o.max_context) {""",
"""            sp.embd_rows = geni ? row_ptr.data() : nullptr;
            // TP2: the peer runs every layer too, and it has no way to read the image rows from the primary's
            // ring - it gathers token ids, so an image cell would become the generic <|image_pad|> embedding.
            // Hand it the same row pointers (the rows are the caller's host memory, readable by both devices).
            if (tp2_on && tp1 != nullptr) tp1->sp.embd_rows = sp.embd_rows;
            if (n + max_new + 8 > o.max_context) {""", "D-peer-embd-rows")

open(p, "w").write(src)
print("PATCHED")
