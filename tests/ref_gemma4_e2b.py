#!/usr/bin/env python3
"""Independent Python/NumPy reference forward pass for Gemma 4 E2B GGUF.

Reads tensors directly from the pinned official Q4_0 GGUF file (no llama.cpp/ggml),
dequantizes per block in FP32, runs exact full causal forward pass, and saves
layer checkpoints (PLE, Q/K/V, layers 0/4/13/14/15/34, final logits) for C++ diffing.
"""
import argparse
import json
import math
import mmap
import os
import struct
import time
import numpy as np


def read_gguf_tensors(mm):
    pos = 0
    assert mm[0:4] == b"GGUF"
    pos = 4
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, pos)
    pos += 20
    assert ver == 3

    def read_str():
        nonlocal pos
        (n,) = struct.unpack_from("<Q", mm, pos)
        pos += 8
        s = mm[pos : pos + n].decode("utf-8", errors="replace")
        pos += n
        return s

    def skip_val(t):
        nonlocal pos
        if t in (0, 1, 7):
            pos += 1
        elif t in (2, 3):
            pos += 2
        elif t in (4, 5, 6):
            pos += 4
        elif t in (10, 11, 12):
            pos += 8
        elif t == 8:
            (n,) = struct.unpack_from("<Q", mm, pos)
            pos += 8 + n
        elif t == 9:
            at, alen = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            if at in (0, 1, 7):
                pos += alen
            elif at in (2, 3):
                pos += alen * 2
            elif at in (4, 5, 6):
                pos += alen * 4
            elif at in (10, 11, 12):
                pos += alen * 8
            else:
                for _ in range(alen):
                    skip_val(at)
        else:
            raise ValueError(f"Unknown GGUF type {t}")

    alignment = 32
    for _ in range(n_kv):
        k = read_str()
        (vt,) = struct.unpack_from("<I", mm, pos)
        pos += 4
        if k == "general.alignment" and vt == 4:
            (alignment,) = struct.unpack_from("<I", mm, pos)
            pos += 4
        else:
            skip_val(vt)

    raw = []
    for _ in range(n_tensors):
        name = read_str()
        (ndims,) = struct.unpack_from("<I", mm, pos)
        pos += 4
        ne = list(struct.unpack_from(f"<{ndims}Q", mm, pos))
        pos += 8 * ndims
        tcode, rel_off = struct.unpack_from("<IQ", mm, pos)
        pos += 12
        raw.append((name, tcode, ne, rel_off))

    rem = pos % alignment
    data_offset = pos if rem == 0 else pos + (alignment - rem)

    tensors = {}
    for name, tcode, ne, rel_off in raw:
        tensors[name] = (tcode, ne, data_offset + rel_off)
    return tensors


def dequant_q4_0_matrix(mm, offset, ne0, ne1):
    """Dequantize [ne1, ne0] Q4_0 matrix to float32."""
    n_blocks_row = ne0 // 32
    total_blocks = ne1 * n_blocks_row
    raw = np.frombuffer(mm, dtype=np.uint8, count=total_blocks * 18, offset=offset)
    raw = raw.reshape(total_blocks, 18)
    d = raw[:, 0:2].view(np.float16).astype(np.float32)  # [total_blocks, 1]
    qs = raw[:, 2:18]  # [total_blocks, 16]
    lo = (qs & 0x0F).astype(np.int8) - 8
    hi = (qs >> 4).astype(np.int8) - 8
    out = np.empty((total_blocks, 32), dtype=np.float32)
    out[:, 0:16] = lo * d
    out[:, 16:32] = hi * d
    return out.reshape(ne1, ne0)


def dequant_q6_k_rows(mm, offset, ne0, row_indices):
    """Dequantize selected rows of Q6_K matrix [vocab, ne0] -> [len(row_indices), ne0]."""
    n_blocks_row = ne0 // 256
    row_bytes = n_blocks_row * 210
    out = np.empty((len(row_indices), ne0), dtype=np.float32)
    for r_i, row_id in enumerate(row_indices):
        raw = np.frombuffer(mm, dtype=np.uint8, count=row_bytes, offset=offset + row_id * row_bytes)
        raw = raw.reshape(n_blocks_row, 210)
        ql = raw[:, 0:128]
        qh = raw[:, 128:192]
        sc = raw[:, 192:208].view(np.int8).astype(np.float32)  # [nb, 16]
        d = raw[:, 208:210].view(np.float16).astype(np.float32)  # [nb, 1]
        # Vectorized unpack for all 256 elements per block
        blk = np.empty((n_blocks_row, 256), dtype=np.float32)
        for h in range(2):
            for c in range(4):
                lo = (ql[:, 64 * h + 32 * (c & 1) : 64 * h + 32 * (c & 1) + 32] >> (4 * (c >> 1))) & 0x0F
                hi = (qh[:, 32 * h : 32 * h + 32] >> (2 * c)) & 0x03
                q = (lo.astype(np.int32) + 16 * hi.astype(np.int32) - 32).astype(np.float32)
                j0 = 128 * h + 32 * c
                blk[:, j0 : j0 + 16] = q[:, 0:16] * (d * sc[:, (j0 // 16) : (j0 // 16) + 1])
                blk[:, j0 + 16 : j0 + 32] = q[:, 16:32] * (d * sc[:, (j0 // 16 + 1) : (j0 // 16 + 2)])
        out[r_i] = blk.reshape(ne0)
    return out


def matvec_q6_k_full(mm, offset, ne0, ne1, x):
    """Exact chunked matvec for [ne1, ne0] Q6_K matrix @ x (shape [ne0]) -> [ne1]."""
    chunk = 4096
    n_blocks_row = ne0 // 256
    row_bytes = n_blocks_row * 210
    logits = np.empty(ne1, dtype=np.float32)
    for start in range(0, ne1, chunk):
        end = min(ne1, start + chunk)
        rows = end - start
        raw = np.frombuffer(mm, dtype=np.uint8, count=rows * row_bytes, offset=offset + start * row_bytes)
        raw = raw.reshape(rows * n_blocks_row, 210)
        ql = raw[:, 0:128]
        qh = raw[:, 128:192]
        sc = raw[:, 192:208].view(np.int8).astype(np.float32)
        d = raw[:, 208:210].view(np.float16).astype(np.float32)
        blk = np.empty((rows * n_blocks_row, 256), dtype=np.float32)
        for h in range(2):
            for c in range(4):
                lo = (ql[:, 64 * h + 32 * (c & 1) : 64 * h + 32 * (c & 1) + 32] >> (4 * (c >> 1))) & 0x0F
                hi = (qh[:, 32 * h : 32 * h + 32] >> (2 * c)) & 0x03
                q = (lo.astype(np.int32) + 16 * hi.astype(np.int32) - 32).astype(np.float32)
                j0 = 128 * h + 32 * c
                blk[:, j0 : j0 + 16] = q[:, 0:16] * (d * sc[:, (j0 // 16) : (j0 // 16) + 1])
                blk[:, j0 + 16 : j0 + 32] = q[:, 16:32] * (d * sc[:, (j0 // 16 + 1) : (j0 // 16 + 2)])
        W = blk.reshape(rows, ne0)
        logits[start:end] = W @ x
    return logits


def get_f32(mm, tensors, name):
    tcode, ne, off = tensors[name]
    assert tcode == 0
    cnt = int(np.prod(ne))
    return np.frombuffer(mm, dtype=np.float32, count=cnt, offset=off).copy()


def get_f16_mat(mm, tensors, name):
    tcode, ne, off = tensors[name]
    assert tcode == 1
    return np.frombuffer(mm, dtype=np.float16, count=ne[0] * ne[1], offset=off).reshape(ne[1], ne[0]).astype(np.float32)


def get_q4_mat(mm, tensors, name):
    tcode, ne, off = tensors[name]
    assert tcode == 2
    return dequant_q4_0_matrix(mm, off, ne[0], ne[1])


def rms_norm(x, w=None, eps=1e-6):
    # x: [..., D]
    ms = np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps)
    y = x * (ms ** np.float32(-0.5))
    if w is not None:
        y = y * w
    return y.astype(np.float32)


def gelu_tanh(x):
    c = np.float32(math.sqrt(2.0 / math.pi))
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c * (x + np.float32(0.044715) * x * x * x)))


def apply_rope(x, positions, head_dim, theta, rope_freqs=None):
    # x: [seq, n_heads, head_dim]
    half = head_dim // 2
    j = np.arange(half, dtype=np.float64)
    inv_freq = theta ** (-2.0 * j / head_dim)
    if rope_freqs is not None:
        inv_freq = inv_freq / rope_freqs.astype(np.float64)
    angles = positions[:, None].astype(np.float64) * inv_freq[None, :]  # [seq, half]
    cos = np.cos(angles).astype(np.float32)[:, None, :]
    sin = np.sin(angles).astype(np.float32)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return np.concatenate([y1, y2], axis=-1)


def run_reference(model_path, token_ids, out_npz=None):
    t0 = time.time()
    f = open(model_path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    tensors = read_gguf_tensors(mm)

    seq = len(token_ids)
    positions = np.arange(seq, dtype=np.int64)
    eps = 1e-6

    # 1. Input embeddings + PLE
    _, emb_ne, emb_off = tensors["token_embd.weight"]
    emb_raw = dequant_q6_k_rows(mm, emb_off, emb_ne[0], token_ids)  # [seq, 1536]
    x = emb_raw * np.float32(math.sqrt(1536.0))

    W_ple = get_f16_mat(mm, tensors, "per_layer_model_proj.weight")  # [8960, 1536]
    ple_proj_norm = get_f32(mm, tensors, "per_layer_proj_norm.weight")  # [256]
    ple_proj = (x @ W_ple.T) * np.float32(1.0 / math.sqrt(1536.0))  # [seq, 8960]
    ple_proj = ple_proj.reshape(seq, 35, 256)
    ple_proj = rms_norm(ple_proj, ple_proj_norm, eps)

    _, ple_ne, ple_off = tensors["per_layer_token_embd.weight"]
    ple_tok = dequant_q6_k_rows(mm, ple_off, ple_ne[0], token_ids).reshape(seq, 35, 256)
    ple = (ple_proj + np.float32(16.0) * ple_tok) * np.float32(1.0 / math.sqrt(2.0))

    rope_freqs = get_f32(mm, tensors, "rope_freqs.weight")  # [256]

    checkpoints = {
        "input_ids": np.array(token_ids, dtype=np.int32),
        "x_init": x.copy(),
        "ple": ple.copy(),
    }

    kv_cache = {}
    for layer in range(35):
        is_global = (layer % 5 == 4)
        has_kv = (layer < 15)
        kv_source = layer if has_kv else (14 if is_global else 13)
        head_dim = 512 if is_global else 256
        theta = 1000000.0 if is_global else 10000.0
        pfx = f"blk.{layer}."

        # Attention
        h = rms_norm(x, get_f32(mm, tensors, pfx + "attn_norm.weight"), eps)
        Wq = get_q4_mat(mm, tensors, pfx + "attn_q.weight")
        q = (h @ Wq.T).reshape(seq, 8, head_dim)
        q = rms_norm(q, get_f32(mm, tensors, pfx + "attn_q_norm.weight"), eps)
        q = apply_rope(q, positions, head_dim, theta, rope_freqs if is_global else None)

        if has_kv:
            Wk = get_q4_mat(mm, tensors, pfx + "attn_k.weight")
            Wv = get_q4_mat(mm, tensors, pfx + "attn_v.weight")
            k = (h @ Wk.T).reshape(seq, 1, head_dim)
            v = (h @ Wv.T).reshape(seq, 1, head_dim)
            k = rms_norm(k, get_f32(mm, tensors, pfx + "attn_k_norm.weight"), eps)
            k = apply_rope(k, positions, head_dim, theta, rope_freqs if is_global else None)
            v = rms_norm(v, None, eps)
            kv_cache[layer] = (k, v)
        else:
            k, v = kv_cache[kv_source]

        if layer in (0, 4, 13, 14):
            checkpoints[f"layer_{layer}_q"] = q.copy()
            checkpoints[f"layer_{layer}_k"] = k.copy()
            checkpoints[f"layer_{layer}_v"] = v.copy()

        # Scores: [8, seq, seq], scaling = 1.0
        # q: [seq, 8, D] -> [8, seq, D], k: [seq, 1, D] -> [1, seq, D]
        q_t = q.transpose(1, 0, 2)
        k_t = k[:, 0, :]  # [seq, D]
        v_t = v[:, 0, :]  # [seq, D]
        scores = np.einsum("hqd,kd->hqk", q_t, k_t, optimize=True)
        # Causal + sliding window mask
        mask = np.zeros((seq, seq), dtype=np.float32)
        for t in range(seq):
            lo = 0 if is_global else max(0, t - 511)
            mask[t, :lo] = -1e30
            mask[t, t + 1 :] = -1e30
        scores = scores + mask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        attn_out = np.einsum("hqk,kd->hqd", probs, v_t, optimize=True)  # [8, seq, D]
        attn_out = attn_out.transpose(1, 0, 2).reshape(seq, 8 * head_dim)

        Wo = get_q4_mat(mm, tensors, pfx + "attn_output.weight")
        a = attn_out @ Wo.T
        x = x + rms_norm(a, get_f32(mm, tensors, pfx + "post_attention_norm.weight"), eps)

        # FFN
        u = rms_norm(x, get_f32(mm, tensors, pfx + "ffn_norm.weight"), eps)
        Wgate = get_q4_mat(mm, tensors, pfx + "ffn_gate.weight")
        Wup = get_q4_mat(mm, tensors, pfx + "ffn_up.weight")
        Wdown = get_q4_mat(mm, tensors, pfx + "ffn_down.weight")
        f_mid = gelu_tanh(u @ Wgate.T) * (u @ Wup.T)
        f_out = f_mid @ Wdown.T
        x = x + rms_norm(f_out, get_f32(mm, tensors, pfx + "post_ffw_norm.weight"), eps)

        # PLE injection
        Winp = get_q4_mat(mm, tensors, pfx + "inp_gate.weight")
        Wproj = get_q4_mat(mm, tensors, pfx + "proj.weight")
        z = (gelu_tanh(x @ Winp.T) * ple[:, layer, :]) @ Wproj.T
        x = x + rms_norm(z, get_f32(mm, tensors, pfx + "post_norm.weight"), eps)
        scale = get_f32(mm, tensors, pfx + "layer_output_scale.weight")[0]
        x = x * scale

        if layer in (0, 4, 13, 14, 15, 34):
            checkpoints[f"layer_{layer}_out"] = x.copy()
            print(f"  layer {layer:2d}: norm={np.linalg.norm(x[-1]):.6f}, first4={x[-1, :4]}")

    # Final output
    x_norm = rms_norm(x[-1], get_f32(mm, tensors, "output_norm.weight"), eps)
    raw_logits = matvec_q6_k_full(mm, emb_off, emb_ne[0], emb_ne[1], x_norm)
    logits = np.float32(30.0) * np.tanh(raw_logits / np.float32(30.0))
    checkpoints["last_x_norm"] = x_norm
    checkpoints["last_logits"] = logits

    top5 = np.argsort(logits)[-5:][::-1]
    print(f"Done in {time.time() - t0:.2f}s. Top-5 next tokens:")
    for tid in top5:
        print(f"  id={int(tid):6d}  logit={float(logits[tid]):.6f}")

    if out_npz:
        np.savez(out_npz, **checkpoints)
        print(f"Saved reference checkpoints to {out_npz}")

    mm.close()
    f.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="Path to gemma-4-E2B_q4_0-it.gguf")
    ap.add_argument("--ids", default="2,105,2364,107,9259,236764,67007,236888,106,107,105,4368,107")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    ids = [int(x) for x in args.ids.split(",") if x.strip()]
    run_reference(args.model, ids, args.out or None)
