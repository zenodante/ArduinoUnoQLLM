#!/usr/bin/env python3
"""Independent Python/NumPy reference for Gemma 4 E2B Assistant (MTP drafter).

Reads official safetensors BF16 weights + main GGUF token_embd & ref_en_arduino.npz
(last_x_norm, layer_13_k/v, layer_14_k/v) and predicts draft tokens step 1..3.
"""
import argparse
import json
import math
import mmap
from pathlib import Path
import struct
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ref_gemma4_e2b import read_gguf_tensors, dequant_q6_k_rows, rms_norm, gelu_tanh, apply_rope


def load_safetensors(path):
    f = open(path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    hlen = struct.unpack_from("<Q", mm, 0)[0]
    hdr = json.loads(mm[8 : 8 + hlen])
    base = 8 + hlen

    def get_bf16(name):
        v = hdr[name]
        s, e = v["data_offsets"]
        u16 = np.frombuffer(mm, dtype=np.uint16, count=(e - s) // 2, offset=base + s)
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(v["shape"])

    def get_i64(name):
        v = hdr[name]
        s, e = v["data_offsets"]
        return np.frombuffer(mm, dtype=np.int64, count=(e - s) // 8, offset=base + s).copy()

    return f, mm, get_bf16, get_i64


def run_assistant_ref(gguf_path, st_path, npz_path, first_tok_id=9259, n_steps=3):
    ref = np.load(npz_path)
    # Main model layer 13 (local SWA, D=256) and layer 14 (global, D=512) K/V: [seq, 1, D]
    k13 = ref["layer_13_k"][:, 0, :]
    v13 = ref["layer_13_v"][:, 0, :]
    k14 = ref["layer_14_k"][:, 0, :]
    v14 = ref["layer_14_v"][:, 0, :]
    seq_len = k13.shape[0]
    h_post_norm = ref["last_x_norm"]          # [1536]
    h_pre_norm = ref["layer_34_out"][-1]      # [1536]

    gf = open(gguf_path, "rb")
    gmm = mmap.mmap(gf.fileno(), 0, access=mmap.ACCESS_READ)
    gtensors = read_gguf_tensors(gmm)
    _, emb_ne, emb_off = gtensors["token_embd.weight"]
    _, rf_ne, rf_off = gtensors["rope_freqs.weight"]
    rope_freqs = np.frombuffer(gmm, dtype=np.float32, count=256, offset=rf_off).copy()

    sf, smm, get_bf16, get_i64 = load_safetensors(st_path)
    W_pre = get_bf16("pre_projection.weight")          # [256, 3072]
    W_post = get_bf16("post_projection.weight")        # [1536, 256]
    W_norm = get_bf16("model.norm.weight")             # [256]
    W_cent = get_bf16("masked_embedding.centroids.weight")  # [2048, 256]
    ordering = get_i64("masked_embedding.token_ordering").reshape(2048, 128)
    # Raw BF16 view of embed_tokens [262144, 256] for fast cluster lookup
    hlen = struct.unpack_from("<Q", smm, 0)[0]
    hdr = json.loads(smm[8 : 8 + hlen])
    emb_s, emb_e = hdr["model.embed_tokens.weight"]["data_offsets"]
    emb_u16 = np.frombuffer(smm, dtype=np.uint16, count=(emb_e - emb_s) // 2, offset=8 + hlen + emb_s).reshape(262144, 256)

    layers = []
    for i in range(4):
        p = f"model.layers.{i}."
        layers.append({
            "in_norm": get_bf16(p + "input_layernorm.weight"),
            "q_proj": get_bf16(p + "self_attn.q_proj.weight"),
            "q_norm": get_bf16(p + "self_attn.q_norm.weight"),
            "o_proj": get_bf16(p + "self_attn.o_proj.weight"),
            "post_attn_norm": get_bf16(p + "post_attention_layernorm.weight"),
            "pre_ff_norm": get_bf16(p + "pre_feedforward_layernorm.weight"),
            "gate": get_bf16(p + "mlp.gate_proj.weight"),
            "up": get_bf16(p + "mlp.up_proj.weight"),
            "down": get_bf16(p + "mlp.down_proj.weight"),
            "post_ff_norm": get_bf16(p + "post_feedforward_layernorm.weight"),
            "scale": float(get_bf16(p + "layer_scalar")[0]),
        })

    def draft_step(tok_id, hidden_1536, pos_id):
        # Target scaled word embedding: sqrt(1536) * E[tok_id]
        tok_emb = dequant_q6_k_rows(gmm, emb_off, emb_ne[0], [tok_id])[0] * np.float32(math.sqrt(1536.0))
        cat = np.concatenate([tok_emb, hidden_1536], axis=0)  # [3072]
        x = W_pre @ cat  # [256]
        pos_arr = np.array([pos_id], dtype=np.int64)

        for i in range(4):
            L = layers[i]
            is_global = (i == 3)
            D = 512 if is_global else 256
            theta = 1000000.0 if is_global else 10000.0
            h = rms_norm(x, L["in_norm"])
            q = (L["q_proj"] @ h).reshape(1, 4, D)
            q = rms_norm(q, L["q_norm"])
            q = apply_rope(q, pos_arr, D, theta, rope_freqs if is_global else None)[0]  # [4, D]

            K = k14 if is_global else k13[-512:]
            V = v14 if is_global else v13[-512:]
            scores = q @ K.T  # [4, kv_len], scaling=1.0
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            ao = (probs @ V).reshape(4 * D)
            x = x + rms_norm(L["o_proj"] @ ao, L["post_attn_norm"])

            u = rms_norm(x, L["pre_ff_norm"])
            f = L["down"] @ (gelu_tanh(L["gate"] @ u) * (L["up"] @ u))
            x = x + rms_norm(f, L["post_ff_norm"])
            x = x * np.float32(L["scale"])

        h_out = rms_norm(x, W_norm)  # [256]
        next_hidden = W_post @ h_out  # [1536]

        # Clustered LM head: top-32 centroids -> 4096 rows
        cent_logits = W_cent @ h_out
        top_c = np.argpartition(cent_logits, -32)[-32:]
        cand_ids = ordering[top_c].reshape(-1)  # [4096]
        cand_emb = (emb_u16[cand_ids].astype(np.uint32) << 16).view(np.float32)  # [4096, 256]
        cand_logits = cand_emb @ h_out
        best_idx = int(np.argmax(cand_logits))
        top5_local = np.argsort(cand_logits)[-5:][::-1]
        top5 = [(int(cand_ids[j]), round(float(cand_logits[j]), 3)) for j in top5_local]
        return int(cand_ids[best_idx]), next_hidden, h_out, top5

    for label, h0 in [("post_output_norm (hidden_states[-1])", h_post_norm), ("pre_output_norm (layer_34_out)", h_pre_norm)]:
        print(f"\n=== Testing input hidden: {label} (prompt='Hello, Arduino!', first_tok={first_tok_id} 'Hello') ===")
        tok = first_tok_id
        hid = h0
        for step in range(n_steps):
            nxt, hid, h_out, top5 = draft_step(tok, hid, seq_len)
            print(f"  draft step {step+1}: pred={nxt:6d}  top5={top5}")
            tok = nxt

    del emb_u16, W_pre, W_post, W_norm, W_cent, layers, rope_freqs
    smm.close(); sf.close(); gmm.close(); gf.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf", help="Path to gemma-4-E2B_q4_0-it.gguf")
    ap.add_argument("assistant", help="Path to gemma-4-E2B-assistant.safetensors")
    ap.add_argument("ref_npz", help="Path to reference .npz from ref_gemma4_e2b.py")
    ap.add_argument("--first-tok", type=int, default=9259)
    ap.add_argument("--steps", type=int, default=3)
    args = ap.parse_args()
    run_assistant_ref(args.gguf, args.assistant, args.ref_npz, args.first_tok, args.steps)
