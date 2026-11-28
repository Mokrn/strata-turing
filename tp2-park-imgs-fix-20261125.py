import sys
p = "/data/strata-ampere/src/program/generate.cpp"
src = open(p).read()

def rep(old, new, tag):
    global src
    n = src.count(old)
    if n != 1:
        print(f"FAIL {tag}: anchor count={n}"); sys.exit(1)
    src = src.replace(old, new, 1); print(f"OK {tag}")

# A) pooled / threads capture: the TP2 peer part and the layer-split parts carry only ids today, so a
#    conversation with an image fails conversation_state's "checkpoint image identity differs".
rep("""                if (tp1) {
                    if (!c.tp1_part) c.tp1_part = std::make_shared<ConvCheckpoint>();
                    c.tp1_part->ids = c.ids;
                }
                c.stage_parts.resize(stages.size());
                for (ConvCheckpoint& part : c.stage_parts) part.ids = c.ids;""",
"""                if (tp1) {
                    if (!c.tp1_part) c.tp1_part = std::make_shared<ConvCheckpoint>();
                    c.tp1_part->ids = c.ids;
                    // the peer runs the same tokens, so it sees the same image keys; without these the parked
                    // peer part has no images and conversation_state rejects it (identity differs).
                    c.tp1_part->imgs = c.imgs;
                }
                c.stage_parts.resize(stages.size());
                for (ConvCheckpoint& part : c.stage_parts) { part.ids = c.ids; part.imgs = c.imgs; }""",
"A-pooled-peer+stages")

# B) the plain capture path's peer part
rep("""                    if (!c.tp1_part) c.tp1_part = std::make_shared<ConvCheckpoint>();
                    c.tp1_part->ids = c.ids;
                    if (!gpu_sync_ok()) return false;""",
"""                    if (!c.tp1_part) c.tp1_part = std::make_shared<ConvCheckpoint>();
                    c.tp1_part->ids = c.ids;
                    c.tp1_part->imgs = c.imgs;   // (as above: the peer's part needs the image keys)
                    if (!gpu_sync_ok()) return false;""",
"B-plain-peer")

open(p, "w").write(src)
print("PATCHED")
