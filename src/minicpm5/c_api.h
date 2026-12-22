#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct minicpm5_engine minicpm5_engine_t;
typedef struct minicpm5_session minicpm5_session_t;

typedef struct minicpm5_engine_config {
    int threads;                  // 1..4 (default 4)
    int chunk_size;               // prefill batch size (2/4/8/16, default 16)
    int pin_threads;              // 1 to pin workers to cores 0..(T-1)
    int pack_q4k_panels;          // 1 for PackedQ4K4 (default 1)
    int pack_q6k_panels;          // 1 for PackedQ6K8 V+Down (default 1)
    int unpack_head_8bit;         // 1 for PackedQ6K8 LM head (default 1)
    const char *q4k_cache_path;   // optional mmap sidecar for PackedQ4K4
    const char *q6k_cache_path;   // optional mmap sidecar for PackedQ6K8 V+Down
    const char *head_cache_path;  // optional mmap sidecar for PackedQ6K8 LM head
} minicpm5_engine_config_t;

typedef struct minicpm5_session_config {
    int max_context;      // default 2048 (supports up to 32768+)
    int kv_mode;          // 0 = Auto (FP16 < threshold, Q8_0 >= threshold), 1 = FP32, 2 = Q8_0, 3 = FP16
    int kv_q8_threshold;  // Auto-switch threshold in tokens (default 2048)
    uint64_t seed;        // RNG seed
} minicpm5_session_config_t;

typedef struct minicpm5_sampling_config {
    int greedy;           // 1 = greedy argmax, 0 = top-k/top-p sampling
    float temperature;    // default 1.0f
    int top_k;            // default 64
    float top_p;          // default 0.95f
    int spec_lookup;      // 0..3 prompt-lookup speculative draft (greedy only)
    int enable_thinking;  // 0 = off (default, inserts empty <think></think>), 1 = on
} minicpm5_sampling_config_t;

// Streaming UTF-8 token callback. Return 0 to continue, non-zero to stop early.
typedef int (*minicpm5_token_cb)(const char *utf8_piece, size_t len, int32_t token_id, void *user_data);

minicpm5_engine_config_t minicpm5_default_engine_config(void);
minicpm5_session_config_t minicpm5_default_session_config(void);
minicpm5_sampling_config_t minicpm5_default_sampling_config(void);

minicpm5_engine_t *minicpm5_engine_create(const char *gguf_path,
                                          const minicpm5_engine_config_t *cfg,
                                          char *err_buf, size_t err_buf_len);
void minicpm5_engine_destroy(minicpm5_engine_t *engine);

minicpm5_session_t *minicpm5_session_create(minicpm5_engine_t *engine,
                                            const minicpm5_session_config_t *cfg,
                                            char *err_buf, size_t err_buf_len);
void minicpm5_session_reset(minicpm5_session_t *session);
int minicpm5_session_pos(const minicpm5_session_t *session);
void minicpm5_session_destroy(minicpm5_session_t *session);

// Flash KV cache / swap (atomic checksummed CPM5KV01 format).
// Returns number of saved/restored tokens (>= 0), or -1 on error.
int minicpm5_session_save_kv(minicpm5_engine_t *engine,
                             const minicpm5_session_t *session,
                             const char *path,
                             char *err_buf, size_t err_buf_len);
int minicpm5_session_load_kv(minicpm5_engine_t *engine,
                             minicpm5_session_t *session,
                             const char *path,
                             char *err_buf, size_t err_buf_len);

// Single-turn text chat convenience API with streaming UTF-8 callback.
// Returns number of generated tokens (>= 0), or -1 on error.
int minicpm5_generate_chat(minicpm5_engine_t *engine,
                           minicpm5_session_t *session,
                           const char *system_prompt,
                           const char *user_prompt,
                           int max_tokens,
                           const minicpm5_sampling_config_t *samp,
                           minicpm5_token_cb cb,
                           void *user_data,
                           char *err_buf, size_t err_buf_len);

#ifdef __cplusplus
}
#endif
