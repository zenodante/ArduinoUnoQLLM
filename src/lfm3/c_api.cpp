#include "lfm3/c_api.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "lfm3/forward.hpp"
#include "lfm3/model_view.hpp"
#include "lfm3/session.hpp"
#include "lfm3/text.hpp"

struct lfm3_engine {
    lfm3::ModelView model;
    lfm3::Tokenizer tokenizer;
    lfm3::Engine engine;
};

struct lfm3_session {
    lfm3::Session session;
};

struct lfm3_snapshot {
    lfm3::SessionSnapshot snapshot;
};

static void set_err(char *buf, size_t len, const std::string &msg) {
    if (!buf || len == 0) return;
    std::snprintf(buf, len, "%s", msg.c_str());
}

extern "C" {

lfm3_engine_config_t lfm3_default_engine_config(void) {
    lfm3_engine_config_t c{};
    c.threads = 4;
    c.chunk_size = 8;
    c.pin_threads = 0;
    c.head_layout = 0;
    c.prune_tail_layers = 1;
    c.fuse_shortconv = 1;
    c.ktiled_down = 1;
    c.down_k_tile = 1536;
    c.pack_cache_path = nullptr;
    return c;
}

lfm3_session_config_t lfm3_default_session_config(void) {
    lfm3_session_config_t c{};
    c.max_context = 4096;
    c.kv_mode = 0;
    c.kv_q8_threshold = 2048;
    c.seed = 42;
    return c;
}

lfm3_sampling_config_t lfm3_default_sampling_config(void) {
    lfm3_sampling_config_t c{};
    c.greedy = 1;
    c.temperature = 0.1f;
    c.top_k = 50;
    c.repetition_penalty = 1.1f;
    c.spec_lookup = 0;
    c.enable_thinking = 0;
    return c;
}

lfm3_engine_t *lfm3_engine_create(const char *gguf_path,
                                  const lfm3_engine_config_t *cfg,
                                  char *err_buf, size_t err_buf_len) {
    if (!gguf_path) {
        set_err(err_buf, err_buf_len, "gguf_path is null");
        return nullptr;
    }
    try {
        auto *e = new lfm3_engine();
        e->model.open(gguf_path);
        e->tokenizer.init(e->model);
        lfm3::EngineOptions opts;
        lfm3_engine_config_t c = cfg ? *cfg : lfm3_default_engine_config();
        opts.threads = c.threads > 0 ? c.threads : 4;
        opts.chunk_size = c.chunk_size > 0 ? c.chunk_size : 8;
        opts.pin_threads = (c.pin_threads != 0);
        if (c.head_layout >= 0 && c.head_layout <= 4) {
            opts.head_layout = static_cast<lfm3::HeadLayout>(c.head_layout);
        }
        opts.prune_tail_layers = (c.prune_tail_layers != 0);
        opts.fuse_shortconv = (c.fuse_shortconv != 0);
        opts.ktiled_down = (c.ktiled_down != 0);
        opts.down_k_tile = (c.down_k_tile == 512 || c.down_k_tile == 1536) ? c.down_k_tile : 1536;
        if (c.pack_cache_path) opts.pack_cache_path = c.pack_cache_path;
        e->engine.init(e->model, opts);
        return e;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_buf_len, ex.what());
        return nullptr;
    }
}

void lfm3_engine_destroy(lfm3_engine_t *engine) {
    delete engine;
}

lfm3_session_t *lfm3_session_create(lfm3_engine_t *engine,
                                    const lfm3_session_config_t *cfg,
                                    char *err_buf, size_t err_buf_len) {
    if (!engine) {
        set_err(err_buf, err_buf_len, "engine is null");
        return nullptr;
    }
    try {
        auto *s = new lfm3_session();
        lfm3_session_config_t c = cfg ? *cfg : lfm3_default_session_config();
        lfm3::SessionConfig scfg;
        scfg.max_context = c.max_context > 0 ? c.max_context : 4096;
        if (c.kv_mode == 1) scfg.kv_precision = lfm3::KvPrecision::FP16;
        else if (c.kv_mode == 2) scfg.kv_precision = lfm3::KvPrecision::Q8_0;
        else if (c.kv_mode == 3) scfg.kv_precision = lfm3::KvPrecision::FP32;
        else scfg.kv_precision = lfm3::KvPrecision::Auto;
        scfg.kv_q8_threshold = c.kv_q8_threshold > 0 ? c.kv_q8_threshold : 2048;
        scfg.seed = c.seed;
        s->session.init(engine->model, scfg);
        s->session.set_compute_signature(uint32_t(engine->engine.options().backend), lfm3::kComputeMathVersion);
        return s;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_buf_len, ex.what());
        return nullptr;
    }
}

void lfm3_session_reset(lfm3_session_t *session) {
    if (session) session->session.reset();
}

int lfm3_session_pos(const lfm3_session_t *session) {
    return session ? session->session.pos() : 0;
}

void lfm3_session_destroy(lfm3_session_t *session) {
    delete session;
}

lfm3_snapshot_t *lfm3_session_snapshot(const lfm3_session_t *session) {
    if (!session) return nullptr;
    try {
        auto *snap = new lfm3_snapshot();
        snap->snapshot = session->session.snapshot();
        return snap;
    } catch (...) {
        return nullptr;
    }
}

int lfm3_session_restore(lfm3_session_t *session, const lfm3_snapshot_t *snapshot) {
    if (!session || !snapshot) return -1;
    try {
        session->session.restore_snapshot(snapshot->snapshot);
        return session->session.pos();
    } catch (...) {
        return -1;
    }
}

void lfm3_snapshot_destroy(lfm3_snapshot_t *snapshot) {
    delete snapshot;
}

int lfm3_session_save_cache(lfm3_engine_t *engine,
                            const lfm3_session_t *session,
                            const char *path,
                            char *err_buf, size_t err_buf_len) {
    if (!engine || !session || !path) {
        set_err(err_buf, err_buf_len, "null argument");
        return -1;
    }
    try {
        auto r = session->session.save_cache(engine->model, path);
        if (!r.ok) {
            set_err(err_buf, err_buf_len, r.error);
            return -1;
        }
        return r.saved_tokens;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_buf_len, ex.what());
        return -1;
    }
}

int lfm3_session_load_cache(lfm3_engine_t *engine,
                            lfm3_session_t *session,
                            const char *path,
                            char *err_buf, size_t err_buf_len) {
    if (!engine || !session || !path) {
        set_err(err_buf, err_buf_len, "null argument");
        return -1;
    }
    try {
        auto r = session->session.load_cache(engine->model, path);
        if (!r.hit) {
            set_err(err_buf, err_buf_len, r.reason);
            return -1;
        }
        return r.restored_tokens;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_buf_len, ex.what());
        return -1;
    }
}

int lfm3_generate_chat(lfm3_engine_t *engine,
                       lfm3_session_t *session,
                       const char *system_prompt,
                       const char *user_prompt,
                       int max_tokens,
                       const lfm3_sampling_config_t *samp,
                       lfm3_token_cb cb,
                       void *user_data,
                       lfm3_gen_stats_t *stats_out,
                       char *err_buf, size_t err_buf_len) {
    if (!engine || !session || !user_prompt) {
        set_err(err_buf, err_buf_len, "null argument");
        return -1;
    }
    try {
        lfm3_sampling_config_t sc = samp ? *samp : lfm3_default_sampling_config();
        std::vector<lfm3::ChatTurn> turns;
        if (system_prompt && system_prompt[0] != '\0') {
            lfm3::ChatTurn st; st.role = "system"; st.content = system_prompt;
            turns.push_back(std::move(st));
        }
        lfm3::ChatTurn ut; ut.role = "user"; ut.content = user_prompt;
        turns.push_back(std::move(ut));

        std::string formatted = lfm3::Tokenizer::format_chat(turns, true, sc.enable_thinking != 0);
        auto prompt_ids = engine->tokenizer.encode(formatted, false);

        lfm3::SamplingParams sp;
        sp.greedy = (sc.greedy != 0);
        sp.temperature = sc.temperature;
        sp.top_k = sc.top_k > 0 ? sc.top_k : 50;
        sp.repetition_penalty = sc.repetition_penalty > 0.0f ? sc.repetition_penalty : 1.0f;

        auto on_piece = [&](const std::string &piece, int32_t tid) -> bool {
            if (!cb) return true;
            return cb(piece.data(), piece.size(), tid, user_data) == 0;
        };

        auto res = engine->engine.generate_from_prompt(
            session->session, engine->tokenizer, prompt_ids, max_tokens, sp,
            sc.spec_lookup, sc.enable_thinking != 0, on_piece);

        if (stats_out) {
            stats_out->restored_tokens = res.restored_tokens;
            stats_out->generated_tokens = res.generated_tokens;
            stats_out->spec_proposed = res.spec_proposed;
            stats_out->spec_accepted = res.spec_accepted;
            stats_out->prefill_ms = res.prefill_ms;
            stats_out->first_token_ms = res.first_token_ms;
            stats_out->first_visible_ms = res.first_visible_ms;
            stats_out->decode_ms = res.decode_ms;
            stats_out->total_ms = res.total_ms;
        }
        return res.generated_tokens;
    } catch (const std::exception &ex) {
        set_err(err_buf, err_buf_len, ex.what());
        return -1;
    }
}

}  // extern "C"
