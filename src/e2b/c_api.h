#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct e2b_engine e2b_engine_t;
typedef struct e2b_session e2b_session_t;

typedef struct e2b_engine_config {
    int threads;                // 1..4 (default 4)
    int chunk_size;             // prefill chunk size (default 16)
    int pin_threads;            // 1 to pin workers to cores 0..(T-1)
    int unpack_head_8bit;       // 1 for Q6<8> (+96 MiB, recommended on UNO Q)
    int pack_q4_panels;         // 1 for 4-row packed Q4<4> panels (recommended)
    int prune_prefill_l14;      // 1 for layer-14 prefill pruning
    const char *head_cache_path;       // optional mmap cache for Q6<8> head
    const char *q4_cache_path;         // optional mmap cache for Q4<4> panels
    const char *assistant_path;        // optional Gemma 4 E2B Assistant BF16 safetensors
    const char *assistant_cache_path;  // optional mmap cache for clustered assistant head
    const char *mmproj_path;           // optional official gemma-4-E2B-it-mmproj.gguf (vision encoder)
} e2b_engine_config_t;

typedef struct e2b_session_config {
    int max_context;      // default 1024 (supports up to 32768+)
    int kv_fp32;          // 0 = Auto (FP16 < threshold, Q8_0 >= threshold; default), 1 = FP32, 2 = Q8_0, 3 = force FP16
    uint64_t seed;        // RNG seed for sampling
    int kv_q8_threshold;  // Auto-switch threshold in tokens (default 2048)
} e2b_session_config_t;

typedef struct e2b_sampling_config {
    int greedy;          // 1 = greedy argmax, 0 = official sampling
    float temperature;   // default 1.0f
    int top_k;           // default 64
    float top_p;         // default 0.95f
    int spec_lookup;     // 0 = off, 1 or 2 = prompt-lookup speculative draft (greedy only)
    int draft_k;         // -1 = auto (2 dynamic gap=4.0 if assistant loaded, else 0), 0 = off, 1 or 2
} e2b_sampling_config_t;

// Streaming UTF-8 token callback. Return 0 to continue, non-zero to stop early.
typedef int (*e2b_token_cb)(const char *utf8_piece, size_t len, int32_t token_id, void *user_data);

e2b_engine_config_t e2b_default_engine_config(void);
e2b_session_config_t e2b_default_session_config(void);
e2b_sampling_config_t e2b_default_sampling_config(void);

// Load model GGUF and initialize engine. Returns NULL on error (details in err_buf if provided).
e2b_engine_t *e2b_engine_create(const char *gguf_path,
                                const e2b_engine_config_t *cfg,
                                char *err_buf, size_t err_buf_len);
void e2b_engine_destroy(e2b_engine_t *engine);

// Create / reset / destroy a reusable conversation session (retains loaded model).
e2b_session_t *e2b_session_create(e2b_engine_t *engine,
                                  const e2b_session_config_t *cfg,
                                  char *err_buf, size_t err_buf_len);
void e2b_session_reset(e2b_session_t *session);
int e2b_session_pos(const e2b_session_t *session);
void e2b_session_destroy(e2b_session_t *session);

// Flash KV cache / swap: save or restore full session KV cache + token history atomically.
// Returns number of saved/restored tokens (>= 0), or -1 on error.
int e2b_session_save_kv(e2b_engine_t *engine,
                        const e2b_session_t *session,
                        const char *path,
                        char *err_buf, size_t err_buf_len);
int e2b_session_load_kv(e2b_engine_t *engine,
                        e2b_session_t *session,
                        const char *path,
                        char *err_buf, size_t err_buf_len);

// Single-turn text chat convenience API with streaming UTF-8 callback.
// Returns number of generated tokens (>= 0), or -1 on error.
int e2b_generate_chat(e2b_engine_t *engine,
                      e2b_session_t *session,
                      const char *system_prompt,   // NULL or empty if unused
                      const char *user_prompt,
                      int max_tokens,
                      const e2b_sampling_config_t *samp,
                      e2b_token_cb cb,
                      void *user_data,
                      char *err_buf, size_t err_buf_len);

// Local image + text multimodal chat API (requires mmproj_path in engine config).
// vision_tokens must be one of {70, 140, 280, 560, 1120} (<=0 defaults to 280).
int e2b_generate_chat_with_image(e2b_engine_t *engine,
                                 e2b_session_t *session,
                                 const char *system_prompt,
                                 const char *user_prompt,
                                 const char *image_path,
                                 int vision_tokens,
                                 int max_tokens,
                                 const e2b_sampling_config_t *samp,
                                 e2b_token_cb cb,
                                 void *user_data,
                                 char *err_buf, size_t err_buf_len);

#ifdef __cplusplus
}
#endif
