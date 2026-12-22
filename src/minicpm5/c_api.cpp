#include "minicpm5/c_api.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "minicpm5/forward.hpp"
#include "minicpm5/model_view.hpp"
#include "minicpm5/session.hpp"
#include "minicpm5/text.hpp"

struct minicpm5_engine {
    minicpm5::ModelView model;
    std::unique_ptr<minicpm5::Tokenizer> tokenizer;
    minicpm5::Engine engine;
};

struct minicpm5_session {
    minicpm5::Session session;
};

static void set_err(char *buf, size_t len, const char *msg) {
    if (!buf || len == 0) return;
    std::snprintf(buf, len, "%s", msg ? msg : "unknown error");
}

extern "C" {

minicpm5_engine_config_t minicpm5_default_engine_config(void) {
    minicpm5_engine_config_t c{};
    c.threads = 4;
    c.chunk_size = 32;
    c.pin_threads = 0;
    c.pack_q4k_panels = 1;
    c.pack_q6k_panels = 1;
    c.unpack_head_8bit = 1;
    c.q4k_cache_path = nullptr;
    c.q6k_cache_path = nullptr;
    c.head_cache_path = nullptr;
    return c;
}

minicpm5_session_config_t minicpm5_default_session_config(void) {
    minicpm5_session_config_t c{};
    c.max_context = 2048;
    c.kv_mode = 0;  // Auto
    c.kv_q8_threshold = 2048;
    c.seed = 42;
    return c;
}

minicpm5_sampling_config_t minicpm5_default_sampling_config(void) {
    minicpm5_sampling_config_t c{};
    c.greedy = 1;
    c.temperature = 1.0f;
    c.top_k = 64;
    c.top_p = 0.95f;
    c.spec_lookup = 0;
    c.enable_thinking = 0;
    return c;
}

minicpm5_engine_t *minicpm5_engine_create(const char *gguf_path,
                                          const minicpm5_engine_config_t *cfg,
                                          char *err_buf, size_t err_buf_len) {
    if (!gguf_path || !gguf_path[0]) {
        set_err(err_buf, err_buf_len, "gguf_path is null or empty");
        return nullptr;
    }
    try {
        minicpm5_engine_config_t c = cfg ? *cfg : minicpm5_default_engine_config();
        auto h = std::make_unique<minicpm5_engine>();
        h->model.open(gguf_path);
        h->model.advise_memory();
        h->tokenizer = std::make_unique<minicpm5::Tokenizer>();
        h->tokenizer->init(h->model);

        minicpm5::EngineOptions opts{};
        opts.backend = minicpm5::Backend::NeonA8;
        opts.threads = c.threads > 0 ? c.threads : 4;
        opts.chunk_size = c.chunk_size > 0 ? c.chunk_size : 32;
        opts.pin_threads = c.pin_threads != 0;
        opts.pack_q4k_panels = c.pack_q4k_panels != 0;
        opts.pack_q6k_panels = c.pack_q6k_panels != 0;
        opts.unpack_head_8bit = c.unpack_head_8bit != 0;
        if (c.q4k_cache_path && c.q4k_cache_path[0]) opts.q4k_cache_path = c.q4k_cache_path;
        if (c.q6k_cache_path && c.q6k_cache_path[0]) opts.q6k_cache_path = c.q6k_cache_path;
        if (c.head_cache_path && c.head_cache_path[0]) opts.head_cache_path = c.head_cache_path;
        h->engine.init(h->model, opts);
        return h.release();
    } catch (const std::exception &ex) {
        set_err(err_buf, err_buf_len, ex.what());
        return nullptr;
    }
}

void minicpm5_engine_destroy(minicpm5_engine_t *engine) {
    delete engine;
}

minicpm5_session_t *minicpm5_session_create(minicpm5_engine_t *engine,
                                            const minicpm5_session_config_t *cfg,
                                            char *err_buf, size_t err_buf_len) {
    if (!engine) {
        set_err(err_buf, err_buf_len, "engine is null");
        return nullptr;
    }
    try {
        minicpm5_session_config_t c = cfg ? *cfg : minicpm5_default_session_config();
        minicpm5::SessionConfig sc{};
        sc.max_context = c.max_context > 0 ? c.max_context : 2048;
        sc.kv_q8_threshold = c.kv_q8_threshold > 0 ? c.kv_q8_threshold : 2048;
        sc.seed = c.seed;
        if (c.kv_mode == 1) sc.kv_precision = minicpm5::KvPrecision::FP32;
        else if (c.kv_mode == 2) sc.kv_precision = minicpm5::KvPrecision::Q8_0;
        else if (c.kv_mode == 3) sc.kv_precision = minicpm5::KvPrecision::FP16;
        else sc.kv_precision = minicpm5::KvPrecision::Auto;

        auto s = std::make_unique<minicpm5_session>();
        s->session.init(engine->model, sc);
        return s.release();
    } catch (const std::exception &ex) {
        set_err(err_buf, err_buf_len, ex.what());
        return nullptr;
    }
}

void minicpm5_session_reset(minicpm5_session_t *session) {
    if (session) session->session.reset();
}

int minicpm5_session_pos(const minicpm5_session_t *session) {
    return session ? session->session.pos() : 0;
}

void minicpm5_session_destroy(minicpm5_session_t *session) {
    delete session;
}

int minicpm5_session_save_kv(minicpm5_engine_t *engine,
                             const minicpm5_session_t *session,
                             const char *path,
                             char *err_buf, size_t err_buf_len) {
    if (!engine || !session || !path || !path[0]) {
        set_err(err_buf, err_buf_len, "invalid arguments to minicpm5_session_save_kv");
        return -1;
    }
    try {
        auto res = session->session.save_kv_cache(engine->model, path);
        if (!res.ok) {
            set_err(err_buf, err_buf_len, res.error.c_str());
            return -1;
        }
        return res.saved_tokens;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_buf_len, ex.what());
        return -1;
    }
}

int minicpm5_session_load_kv(minicpm5_engine_t *engine,
                             minicpm5_session_t *session,
                             const char *path,
                             char *err_buf, size_t err_buf_len) {
    if (!engine || !session || !path || !path[0]) {
        set_err(err_buf, err_buf_len, "invalid arguments to minicpm5_session_load_kv");
        return -1;
    }
    try {
        auto res = session->session.load_kv_cache(engine->model, path, nullptr, true);
        if (!res.hit) {
            set_err(err_buf, err_buf_len, res.reason.c_str());
            return -1;
        }
        return res.restored_tokens;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_buf_len, ex.what());
        return -1;
    }
}

int minicpm5_generate_chat(minicpm5_engine_t *engine,
                           minicpm5_session_t *session,
                           const char *system_prompt,
                           const char *user_prompt,
                           int max_tokens,
                           const minicpm5_sampling_config_t *samp_cfg,
                           minicpm5_token_cb cb,
                           void *user_data,
                           char *err_buf, size_t err_buf_len) {
    if (!engine || !session || !user_prompt) {
        set_err(err_buf, err_buf_len, "invalid arguments to minicpm5_generate_chat");
        return -1;
    }
    try {
        minicpm5_sampling_config_t sc = samp_cfg ? *samp_cfg : minicpm5_default_sampling_config();
        minicpm5::SamplingParams sp{};
        sp.greedy = sc.greedy != 0;
        sp.temperature = sc.temperature;
        sp.top_k = sc.top_k;
        sp.top_p = sc.top_p;

        std::vector<minicpm5::ChatTurn> turns;
        if (system_prompt && system_prompt[0]) turns.push_back({"system", system_prompt});
        turns.push_back({"user", user_prompt});
        std::string prompt = minicpm5::Tokenizer::format_chat(turns, true, sc.enable_thinking != 0);
        std::vector<int32_t> ids = engine->tokenizer->encode(prompt, false);

        session->session.reset();
        int32_t next_id = engine->engine.prefill(session->session, ids, sp, true);
        std::vector<int32_t> history = ids;
        minicpm5::Utf8StreamDecoder stream(*engine->tokenizer, true);
        int generated = 0;

        auto emit = [&](int32_t id) -> bool {
            if (engine->tokenizer->is_stop_token(id)) return false;
            std::string piece = stream.push(id);
            ++generated;
            if (cb && !piece.empty()) {
                if (cb(piece.data(), piece.size(), id, user_data) != 0) return false;
            }
            return generated < max_tokens;
        };

        if (max_tokens > 0 && next_id >= 0) {
            bool cont = emit(next_id);
            while (cont && session->session.pos() + 1 < session->session.max_context()) {
                history.push_back(next_id);
                next_id = engine->engine.decode_step(session->session, next_id, sp);
                cont = emit(next_id);
            }
        }
        std::string tail = stream.flush();
        if (cb && !tail.empty()) cb(tail.data(), tail.size(), -1, user_data);
        return generated;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_buf_len, ex.what());
        return -1;
    }
}

}  // extern "C"
