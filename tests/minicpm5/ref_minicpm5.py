#!/usr/bin/env python3
"""Independent Python/NumPy FP32 reference for MiniCPM5-2B-Q4_K_M.gguf (M0-M1 verification).

Directly decodes Q4_K, Q6_K, and F32 tensors from the pinned GGUF file without llama.cpp/ggml,
runs the exact 42-layer Llama-style forward pass, and saves layer checkpoints for C++ comparison.
"""
import argparse
import os
import struct
import sys
import numpy as np


def load_gguf(path):
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    assert data[:4] == b"GGUF", "Not a GGUF file"
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
    pos = 24

    def rs():
        nonlocal pos
        n = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        s = data[pos:pos + n].decode("utf-8", errors="replace")
        pos += n
        return s

    def rv(t):
        nonlocal pos
        if t in (0, 1, 7): v = data[pos]; pos += 1; return v
        if t in (2, 3): v = struct.unpack_from("<H", data, pos)[0]; pos += 2; return v
        if t == 4: v = struct.unpack_from("<I", data, pos)[0]; pos += 4; return v
        if t == 5: v = struct.unpack_from("<i", data, pos)[0]; pos += 4; return v
        if t == 6: v = struct.unpack_from("<f", data, pos)[0]; pos += 4; return v
        if t == 8: return rs()
        if t == 9:
            at, an = struct.unpack_from("<IQ", data, pos); pos += 12
            if at in (0, 1, 7): pos += an; return None
            if at in (2, 3): pos += an * 2; return None
            if at in (4, 5, 6): pos += an * 4; return None
            if at in (10, 11, 12): pos += an * 8; return None
            for _ in range(an): rv(at)
            return None
        if t in (10, 11, 12): v = struct.unpack_from("<Q", data, pos)[0]; pos += 8; return v
        raise ValueError(t)

    meta = {}
    for _ in range(n_kv):
        k = rs()
        t = struct.unpack_from("<I", data, pos)[0]; pos += 4
        v = rv(t)
        if v is not None:
            meta[k] = v

    tensors = {}
    for _ in range(n_tensors):
        name = rs()
        nd = struct.unpack_from("<I", data, pos)[0]; pos += 4
        ne = list(struct.unpack_from(f"<{nd}Q", data, pos)); pos += 8 * nd
        ty, off = struct.unpack_from("<IQ", data, pos); pos += 12
        tensors[name] = (ty, ne, off)

    align = meta.get("general.alignment", 32)
    doff = ((pos + align - 1) // align) * align
    return data, doff, meta, tensors


def dequant_q4_k_matrix(raw_bytes, n_rows, n_cols):
    nb = n_cols // 256
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_rows, nb, 144)
    d = np.frombuffer(np.ascontiguousarray(arr[:, :, 0:2]), dtype=np.float16).astype(np.float32).reshape(n_rows, nb, 1)
    dmin = np.frombuffer(np.ascontiguousarray(arr[:, :, 2:4]), dtype=np.float16).astype(np.float32).reshape(n_rows, nb, 1)
    sc_raw = arr[:, :, 4:16]  # [R, nb, 12]
    qs = arr[:, :, 16:144].reshape(n_rows, nb, 4, 32)

    # Unpack 8 x 6-bit scales and mins
    sc = np.empty((n_rows, nb, 8), dtype=np.uint8)
    mn = np.empty((n_rows, nb, 8), dtype=np.uint8)
    for j in range(4):
        sc[:, :, j] = sc_raw[:, :, j] & 63
        mn[:, :, j] = sc_raw[:, :, j + 4] & 63
    for j in range(4, 8):
        sc[:, :, j] = (sc_raw[:, :, j + 4] & 0x0F) | ((sc_raw[:, :, j - 4] >> 6) << 4)
        mn[:, :, j] = (sc_raw[:, :, j + 4] >> 4) | ((sc_raw[:, :, j] >> 6) << 4)

    out = np.empty((n_rows, nb, 8, 32), dtype=np.float32)
    for ch in range(4):
        qlo = (qs[:, :, ch, :] & 0x0F).astype(np.float32)
        qhi = (qs[:, :, ch, :] >> 4).astype(np.float32)
        out[:, :, 2 * ch, :] = (d * sc[:, :, 2 * ch:2 * ch + 1]) * qlo - (dmin * mn[:, :, 2 * ch:2 * ch + 1])
        out[:, :, 2 * ch + 1, :] = (d * sc[:, :, 2 * ch + 1:2 * ch + 2]) * qhi - (dmin * mn[:, :, 2 * ch + 1:2 * ch + 2])
    return out.reshape(n_rows, n_cols)


def dequant_q6_k_matrix(raw_bytes, n_rows, n_cols):
    nb = n_cols // 256
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_rows, nb, 210)
    ql = arr[:, :, 0:128].reshape(n_rows, nb, 2, 64)
    qh = arr[:, :, 128:192].reshape(n_rows, nb, 2, 32)
    sc = arr[:, :, 192:208].view(np.int8).astype(np.float32).reshape(n_rows, nb, 2, 8)
    d = np.frombuffer(np.ascontiguousarray(arr[:, :, 208:210]), dtype=np.float16).astype(np.float32).reshape(n_rows, nb, 1, 1)

    out = np.empty((n_rows, nb, 2, 128), dtype=np.float32)
    for half in range(2):
        ql0 = ql[:, :, half, 0:32]
        ql1 = ql[:, :, half, 32:64]
        qh0 = qh[:, :, half, :]
        q1 = ((ql0 & 0x0F) | (((qh0 >> 0) & 3) << 4)).astype(np.int32) - 32
        q2 = ((ql1 & 0x0F) | (((qh0 >> 2) & 3) << 4)).astype(np.int32) - 32
        q3 = ((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)).astype(np.int32) - 32
        q4 = ((ql1 >> 4) | (((qh0 >> 6) & 3) << 4)).astype(np.int32) - 32
        s = sc[:, :, half, :]  # [R, nb, 8]
        # Each 16-elem sub-block uses its own scale: [0:16]->is+0, [16:32]->is+1, etc.
        out[:, :, half, 0:16]   = d[:, :, 0, :] * s[:, :, 0:1] * q1[:, :, 0:16]
        out[:, :, half, 16:32]  = d[:, :, 0, :] * s[:, :, 1:2] * q1[:, :, 16:32]
        out[:, :, half, 32:48]  = d[:, :, 0, :] * s[:, :, 2:3] * q2[:, :, 0:16]
        out[:, :, half, 48:64]  = d[:, :, 0, :] * s[:, :, 3:4] * q2[:, :, 16:32]
        out[:, :, half, 64:80]  = d[:, :, 0, :] * s[:, :, 4:5] * q3[:, :, 0:16]
        out[:, :, half, 80:96]  = d[:, :, 0, :] * s[:, :, 5:6] * q3[:, :, 16:32]
        out[:, :, half, 96:112] = d[:, :, 0, :] * s[:, :, 6:7] * q4[:, :, 0:16]
        out[:, :, half, 112:128]= d[:, :, 0, :] * s[:, :, 7:8] * q4[:, :, 16:32]
    return out.reshape(n_rows, n_cols)


def get_tensor(data, doff, tensors, name):
    ty, ne, off = tensors[name]
    start = doff + off
    if ty == 0:  # F32
        n = 1
        for x in ne: n *= x
        return np.frombuffer(data, dtype=np.float32, count=n, offset=start).reshape(ne[::-1]).copy()
    n_cols, n_rows = ne[0], ne[1]
    if ty == 12:
        nb = (n_cols // 256) * 144 * n_rows
        return dequant_q4_k_matrix(data[start:start + nb], n_rows, n_cols)
    if ty == 14:
        nb = (n_cols // 256) * 210 * n_rows
        return dequant_q6_k_matrix(data[start:start + nb], n_rows, n_cols)
    raise ValueError(f"Unsupported type {ty} for {name}")


def rms_norm(x, w, eps=1e-6):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def apply_rope(x, positions, base=5000000.0, neox=False):
    # x: [T, H, D=128]
    T, H, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (base ** (np.arange(0, D, 2, dtype=np.float64) / D))
    ang = positions[:, None].astype(np.float64) * inv_freq[None, :]  # [T, 64]
    c = np.cos(ang).astype(np.float32)[:, None, :]
    s = np.sin(ang).astype(np.float32)[:, None, :]
    out = np.empty_like(x)
    if not neox:
        # Standard Llama GGUF adjacent-pair RoPE (2j, 2j+1)
        x0 = x[:, :, 0::2]
        x1 = x[:, :, 1::2]
        out[:, :, 0::2] = x0 * c - x1 * s
        out[:, :, 1::2] = x0 * s + x1 * c
    else:
        x0 = x[:, :, :half]
        x1 = x[:, :, half:]
        out[:, :, :half] = x0 * c - x1 * s
        out[:, :, half:] = x0 * s + x1 * c
    return out


def silu(x):
    return x / (1.0 + np.exp(-x))


def forward(data, doff, meta, tensors, ids, dump_dir=None, neox=False):
    T = len(ids)
    D = 2048
    n_q, n_kv, hd = 16, 2, 128
    eps = meta.get("llama.attention.layer_norm_rms_epsilon", 1e-6)
    rope_base = meta.get("llama.rope.freq_base", 5000000.0)

    # Row-lookup Q4_K token_embd without dequantizing all 130,560 rows
    ty, ne, off = tensors["token_embd.weight"]
    rb = (2048 // 256) * 144
    x = np.empty((T, D), dtype=np.float32)
    for t, tid in enumerate(ids):
        s = doff + off + tid * rb
        x[t] = dequant_q4_k_matrix(data[s:s + rb], 1, 2048)[0]

    def save(name, arr):
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
            arr.astype(np.float32).tofile(os.path.join(dump_dir, f"{name}.f32"))

    save("x_init_last", x[-1])
    positions = np.arange(T, dtype=np.int64)
    scale = 1.0 / np.sqrt(float(hd))

    for l in range(42):
        p = f"blk.{l}."
        h = rms_norm(x, get_tensor(data, doff, tensors, p + "attn_norm.weight"), eps)
        wq = get_tensor(data, doff, tensors, p + "attn_q.weight")
        wk = get_tensor(data, doff, tensors, p + "attn_k.weight")
        wv = get_tensor(data, doff, tensors, p + "attn_v.weight")
        wo = get_tensor(data, doff, tensors, p + "attn_output.weight")

        q = (h @ wq.T).reshape(T, n_q, hd)
        k = (h @ wk.T).reshape(T, n_kv, hd)
        v = (h @ wv.T).reshape(T, n_kv, hd)

        q = apply_rope(q, positions, rope_base, neox=neox)
        k = apply_rope(k, positions, rope_base, neox=neox)

        if l in (0, 5, 20, 41):
            save(f"layer_{l}_q_last", q[-1].reshape(-1))
            save(f"layer_{l}_k_last", k[-1].reshape(-1))
            save(f"layer_{l}_v_last", v[-1].reshape(-1))

        # Causal GQA (8 Q heads per KV head)
        attn_out = np.zeros((T, n_q, hd), dtype=np.float32)
        for qh in range(n_q):
            kvh = qh // 8
            scores = (q[:, qh, :] @ k[:, kvh, :].T) * scale
            mask = np.triu(np.full((T, T), -1e30, dtype=np.float32), k=1)
            scores = scores + mask
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            attn_out[:, qh, :] = probs @ v[:, kvh, :]

        o = attn_out.reshape(T, D) @ wo.T
        x = x + o

        h2 = rms_norm(x, get_tensor(data, doff, tensors, p + "ffn_norm.weight"), eps)
        wg = get_tensor(data, doff, tensors, p + "ffn_gate.weight")
        wu = get_tensor(data, doff, tensors, p + "ffn_up.weight")
        wd = get_tensor(data, doff, tensors, p + "ffn_down.weight")
        ffn = (silu(h2 @ wg.T) * (h2 @ wu.T)) @ wd.T
        x = x + ffn

        if l in (0, 5, 20, 41):
            save(f"layer_{l}_out_last", x[-1])

    x_norm = rms_norm(x[-1], get_tensor(data, doff, tensors, "output_norm.weight"), eps)
    save("last_x_norm", x_norm)

    # Chunked LM head matvec (saves peak RAM vs dequantizing all 130,560 rows at once)
    ty, ne, off = tensors["output.weight"]
    vocab = ne[1]
    rb_out = (2048 // 256) * 210
    logits = np.empty(vocab, dtype=np.float32)
    chunk = 4096
    for r0 in range(0, vocab, chunk):
        r1 = min(vocab, r0 + chunk)
        s = doff + off + r0 * rb_out
        w = dequant_q6_k_matrix(data[s:s + (r1 - r0) * rb_out], r1 - r0, 2048)
        logits[r0:r1] = w @ x_norm
    save("last_logits", logits)
    top5 = np.argsort(logits)[::-1][:5]
    return logits, [(int(i), float(logits[i])) for i in top5]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--ids", default="0,130072,1863,198,10847,11,53124,0,130073,198,130072,130071,198,8,271,9,271")
    ap.add_argument("--dump-dir", default="")
    ap.add_argument("--neox", action="store_true")
    args = ap.parse_args()
    ids = [int(x) for x in args.ids.split(",") if x]
    data, doff, meta, tensors = load_gguf(args.gguf)
    logits, top5 = forward(data, doff, meta, tensors, ids, args.dump_dir or None, neox=args.neox)
    print(f"neox={args.neox} top5={top5}")
