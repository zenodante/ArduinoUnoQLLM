#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lfm3_engine lfm3_engine_t;
typedef struct lfm3_session lfm3_session_t;
typedef struct lfm3_snapshot lfm3_snapshot_t;

typedef struct lfm3_engine_config {
    int threads;                  // 1..4 (default 4)
    int chunk_size;               // prefill chunk width 1..16 (default 8)
    int pin_threads;              // 1 to pin workers to cores 0..T-1 (Linux)
    int head_layout;              // 0=Auto, 1=PackedQ6_8, 2=PackedQ6K8, 3=PackedQ6K6, 4=RawDirect
    int prune_tail_layers;        // 1=enable tail 2-layer prefill pruning (default 1)
    int fuse_shortconv;           // 1=enable fused ShortConv in_proj+conv (default 1)
    int ktiled_down;              // 1=enable K-tiled Q4Super8 Down (default 1)
    int down_k_tile;              // 512 or 1536 (default 1536)
    const char *pack_cache_path;  // optional mmap sidecar path for packed weights
} lfm3_engine_config_t;

typedef struct lfm3_session_config {
    int max_context;              // default 4096 (supports up to 32768+)
    int kv_mode;                  // 0=Auto, 1=FP16, 2=Q8_0 (Global Q8/SWA FP16), 3=FP32
    int kv_q8_threshold;          // Auto global FP16->Q8_0 promotion threshold (default 2048)
    uint64_t seed;                // RNG seed
} lfm3_session_config_t;

typedef struct lfm3_sampling_config {
    int greedy;                   // 1=deterministic greedy (default), 0=top-k + rep-penalty sampling
    float temperature;            // default 0.1f
    int top_k;                    // default 50
    float repetition_penalty;     // default 1.1f (applied before Top-K truncation)
    int spec_lookup;              // 0..3 history-match lookup draft (default 0)
    int enable_thinking;          // 0=off (default, empty <think></think>), 1=on (<think>)
} lfm3_sampling_config_t;

typedef struct lfm3_gen_stats {
    int restored_tokens;
    int generated_tokens;
    int spec_proposed;
    int spec_accepted;
    double prefill_ms;
    double first_token_ms;
    double first_visible_ms;
    double decode_ms;
    double total_ms;
} lfm3_gen_stats_t;

// Streaming UTF-8 piece callback. Return 0 to continue, non-zero to cancel generation.
typedef int (*lfm3_token_cb)(const char *utf8_piece, size_t len, int32_t token_id, void *user_data);

lfm3_engine_config_t lfm3_default_engine_config(void);
lfm3_session_config_t lfm3_default_session_config(void);
lfm3_sampling_config_t lfm3_default_sampling_config(void);

// Engine lifecycle (read-only shared weights; destroy only after all sessions using it are destroyed).
lfm3_engine_t *lfm3_engine_create(const char *gguf_path,
                                  const lfm3_engine_config_t *cfg,
                                  char *err_buf, size_t err_buf_len);
void lfm3_engine_destroy(lfm3_engine_t *engine);

// Session lifecycle (per-conversation Conv + Global KV + Sliding KV state).
lfm3_session_t *lfm3_session_create(lfm3_engine_t *engine,
                                    const lfm3_session_config_t *cfg,
                                    char *err_buf, size_t err_buf_len);
void lfm3_session_reset(lfm3_session_t *session);
int lfm3_session_pos(const lfm3_session_t *session);
void lfm3_session_destroy(lfm3_session_t *session);

// In-memory snapshot & restore for safe arbitrary-position forking.
lfm3_snapshot_t *lfm3_session_snapshot(const lfm3_session_t *session);
int lfm3_session_restore(lfm3_session_t *session, const lfm3_snapshot_t *snapshot);
void lfm3_snapshot_destroy(lfm3_snapshot_t *snapshot);

// Persistent checksummed LFM3KV01 session cache (returns saved/restored token count >= 0, or -1 on error).
int lfm3_session_save_cache(lfm3_engine_t *engine,
                            const lfm3_session_t *session,
                            const char *path,
                            char *err_buf, size_t err_buf_len);
int lfm3_session_load_cache(lfm3_engine_t *engine,
                            lfm3_session_t *session,
                            const char *path,
                            char *err_buf, size_t err_buf_len);

// Streaming chat generation (returns generated token count >= 0, or -1 on error).
int lfm3_generate_chat(lfm3_engine_t *engine,
                       lfm3_session_t *session,
                       const char *system_prompt,
                       const char *user_prompt,
                       int max_tokens,
                       const lfm3_sampling_config_t *samp,
                       lfm3_token_cb cb,
                       void *user_data,
                       lfm3_gen_stats_t *stats_out,
                       char *err_buf, size_t err_buf_len);

#ifdef __cplusplus
}
#endif
