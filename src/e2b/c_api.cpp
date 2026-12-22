#include "e2b/c_api.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "e2b/forward.hpp"
#include "e2b/model_view.hpp"
#include "e2b/session.hpp"
#include "e2b/text.hpp"

struct e2b_engine {
    e2b::ModelView model;
    e2b::Tokenizer tokenizer;
    e2b::Engine engine;
};

struct e2b_session {
    e2b::Session session;
};

static void write_err(char *buf, size_t len, const char *msg) {
    if (!buf || len == 0) return;
    std::snprintf(buf, len, "%s", msg ? msg : "unknown error");
}

extern "C" {

e2b_engine_config_t e2b_default_engine_config(void) {
    e2b_engine_config_t c{};
    c.threads = 4;
    c.chunk_size = 16;
    c.pin_threads = 0;
    c.unpack_head_8bit = 1;
    c.pack_q4_panels = 1;
    c.prune_prefill_l14 = 1;
    c.head_cache_path = nullptr;
    c.q4_cache_path = nullptr;
    c.assistant_path = nullptr;
    c.assistant_cache_path = nullptr;
    c.mmproj_path = nullptr;
    return c;
}

e2b_session_config_t e2b_default_session_config(void) {
    e2b_session_config_t c{};
    c.max_context = 1024;
    c.kv_fp32 = 0;
    c.seed = 42;
    c.kv_q8_threshold = 2048;
    return c;
}

e2b_sampling_config_t e2b_default_sampling_config(void) {
    e2b_sampling_config_t c{};
    c.greedy = 1;
    c.temperature = 1.0f;
    c.top_k = 64;
    c.top_p = 0.95f;
    c.spec_lookup = 0;
    c.draft_k = -1;
    return c;
}

e2b_engine_t *e2b_engine_create(const char *gguf_path,
                                const e2b_engine_config_t *cfg,
                                char *err_buf, size_t err_buf_len) {
    try {
        if (!gguf_path) {
            write_err(err_buf, err_buf_len, "gguf_path is NULL");
            return nullptr;
        }
        e2b_engine_config_t c = cfg ? *cfg : e2b_default_engine_config();
        auto *h = new e2b_engine();
        h->model.open(gguf_path);
        h->model.advise_memory();
        h->tokenizer.init(h->model);

        e2b::EngineOptions opts;
        opts.backend = e2b::Backend::NeonA8;
        opts.threads = c.threads > 0 ? c.threads : 4;
        opts.chunk_size = c.chunk_size > 0 ? c.chunk_size : 16;
        opts.pin_threads = c.pin_threads != 0;
        opts.unpack_head_8bit = c.unpack_head_8bit != 0;
        opts.pack_q4_panels = c.pack_q4_panels != 0;
        opts.prune_prefill_l14 = c.prune_prefill_l14 != 0;
        opts.keep_full_logits = false;
        if (c.head_cache_path) opts.head_cache_path = c.head_cache_path;
        if (c.q4_cache_path) opts.q4_cache_path = c.q4_cache_path;
        if (c.assistant_path) opts.assistant_path = c.assistant_path;
        if (c.assistant_cache_path) opts.assistant_cache_path = c.assistant_cache_path;
        if (c.mmproj_path) opts.mmproj_path = c.mmproj_path;

        h->engine.init(h->model, opts);
        return h;
    } catch (const std::exception &e) {
        write_err(err_buf, err_buf_len, e.what());
        return nullptr;
    }
}

void e2b_engine_destroy(e2b_engine_t *engine) {
    delete engine;
}

e2b_session_t *e2b_session_create(e2b_engine_t *engine,
                                  const e2b_session_config_t *cfg,
                                  char *err_buf, size_t err_buf_len) {
    try {
        if (!engine) {
            write_err(err_buf, err_buf_len, "engine is NULL");
            return nullptr;
        }
        e2b_session_config_t c = cfg ? *cfg : e2b_default_session_config();
        auto *s = new e2b_session();
        e2b::SessionConfig sc;
        sc.max_context = c.max_context > 0 ? c.max_context : 1024;
        sc.max_chunk = 32;
        sc.kv_precision = (c.kv_fp32 == 1) ? e2b::KvPrecision::FP32
                                            : ((c.kv_fp32 == 2) ? e2b::KvPrecision::Q8_0
                                                                : ((c.kv_fp32 == 3) ? e2b::KvPrecision::FP16
                                                                                    : e2b::KvPrecision::Auto));
        sc.kv_q8_threshold = c.kv_q8_threshold > 0 ? c.kv_q8_threshold : 2048;
        sc.seed = c.seed;
        s->session.init(engine->model, sc);
        return s;
    } catch (const std::exception &e) {
        write_err(err_buf, err_buf_len, e.what());
        return nullptr;
    }
}

void e2b_session_reset(e2b_session_t *session) {
    if (session) session->session.reset();
}

int e2b_session_pos(const e2b_session_t *session) {
    return session ? session->session.pos() : -1;
}

void e2b_session_destroy(e2b_session_t *session) {
    delete session;
}

int e2b_session_save_kv(e2b_engine_t *engine,
                        const e2b_session_t *session,
                        const char *path,
                        char *err_buf, size_t err_buf_len) {
    try {
        if (!engine || !session || !path) {
            write_err(err_buf, err_buf_len, "invalid arguments");
            return -1;
        }
        auto r = session->session.save_kv_cache(engine->model, path);
        if (!r.ok) {
            write_err(err_buf, err_buf_len, r.error.c_str());
            return -1;
        }
        return r.saved_tokens;
    } catch (const std::exception &e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

int e2b_session_load_kv(e2b_engine_t *engine,
                        e2b_session_t *session,
                        const char *path,
                        char *err_buf, size_t err_buf_len) {
    try {
        if (!engine || !session || !path) {
            write_err(err_buf, err_buf_len, "invalid arguments");
            return -1;
        }
        auto r = session->session.load_kv_cache(engine->model, path, nullptr, true);
        if (!r.hit) {
            write_err(err_buf, err_buf_len, r.reason.c_str());
            return -1;
        }
        return r.restored_tokens;
    } catch (const std::exception &e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

int e2b_generate_chat(e2b_engine_t *engine,
                      e2b_session_t *session,
                      const char *system_prompt,
                      const char *user_prompt,
                      int max_tokens,
                      const e2b_sampling_config_t *samp,
                      e2b_token_cb cb,
                      void *user_data,
                      char *err_buf, size_t err_buf_len) {
    try {
        if (!engine || !session || !user_prompt) {
            write_err(err_buf, err_buf_len, "invalid arguments");
            return -1;
        }
        e2b_sampling_config_t sc = samp ? *samp : e2b_default_sampling_config();
        e2b::SamplingParams sp;
        sp.greedy = sc.greedy != 0;
        sp.temperature = sc.temperature;
        sp.top_k = sc.top_k;
        sp.top_p = sc.top_p;

        std::vector<e2b::ChatTurn> turns;
        if (system_prompt && system_prompt[0] != '\0') {
            turns.push_back({"system", system_prompt});
        }
        turns.push_back({"user", user_prompt});
        std::string prompt_str = e2b::Tokenizer::format_chat(turns, true, false);
        auto ids = engine->tokenizer.encode(prompt_str, false);

        int32_t next_id = -1;
        const int cur_pos = session->session.pos();
        const auto &cur_toks = session->session.tokens();
        bool reused_prefix = false;
        if (cur_pos > 0 && cur_pos <= int(ids.size()) && int(cur_toks.size()) >= cur_pos &&
            std::equal(cur_toks.begin(), cur_toks.begin() + cur_pos, ids.begin())) {
            reused_prefix = true;
            if (cur_pos == int(ids.size()) && sp.greedy && session->session.has_last_state()) {
                next_id = session->session.last_greedy_id();
            } else if (cur_pos < int(ids.size())) {
                std::vector<int32_t> suffix(ids.begin() + cur_pos, ids.end());
                next_id = engine->engine.prefill(session->session, suffix, sp, true);
            } else {
                session->session.reset();
                reused_prefix = false;
            }
        }
        if (!reused_prefix) {
            if (session->session.pos() != 0) session->session.reset();
            next_id = engine->engine.prefill(session->session, ids, sp, true);
        }
        if (max_tokens <= 0 || engine->tokenizer.is_stop_token(next_id)) return 0;

        e2b::Utf8StreamDecoder dec(engine->tokenizer, true);
        std::vector<int32_t> history = ids;
        int generated = 0;

        auto emit = [&](int32_t tid) -> bool {
            ++generated;
            std::string piece = dec.push(tid);
            if (cb && !piece.empty()) {
                if (cb(piece.data(), piece.size(), tid, user_data) != 0) return false;
            }
            return true;
        };

        if (!emit(next_id)) return generated;
        const int raw_draft_k = (sc.draft_k < 0) ? (engine->engine.has_assistant() ? 2 : 0) : sc.draft_k;
        const int clamped_draft_k = std::max(0, std::min(raw_draft_k, 2));
        const int clamped_lookup = std::max(0, std::min(sc.spec_lookup, 2));
        int hidden_slot = 0;

        while (generated < max_tokens && session->session.pos() < session->session.max_context()) {
            int32_t cur = next_id;
            int32_t dtoks[2]{};
            int nd = 0;
            const int rem_out = max_tokens - generated;
            const int rem_ctx = session->session.max_context() - session->session.pos();
            if (engine->engine.has_assistant() && clamped_draft_k > 0 && sp.greedy) {
                const int k_eff = std::max(0, std::min({clamped_draft_k, rem_out - 1, rem_ctx - 1}));
                if (k_eff > 0) nd = engine->engine.draft_assistant(session->session, cur, hidden_slot,
                                                                   k_eff, dtoks, 4.0f, &history);
            } else if (clamped_lookup > 0 && sp.greedy) {
                const int k_eff = std::max(0, std::min({clamped_lookup, rem_out - 1, rem_ctx - 1}));
                if (k_eff > 0) {
                    e2b::LookupDraft ld{k_eff, 3, 8};
                    nd = ld.propose(history, cur, dtoks);
                }
            }
            if (nd > 0) {
                int M = 1 + nd;
                int32_t batch[3] = {cur, dtoks[0], dtoks[1]};
                int32_t tnext[3]{};
                int pos0 = session->session.pos();
                engine->engine.verify_step(session->session, batch, M, sp, tnext);
                history.push_back(cur);
                int acc = 0;
                bool done = false;
                for (int d = 0; d < nd; ++d) {
                    if (engine->tokenizer.is_stop_token(tnext[d])) {
                        session->session.set_pos(pos0 + 1 + d);
                        hidden_slot = d;
                        done = true;
                        break;
                    }
                    next_id = tnext[d];
                    if (!emit(next_id) || generated >= max_tokens) {
                        session->session.set_pos(pos0 + 1 + d);
                        hidden_slot = d;
                        done = true;
                        break;
                    }
                    if (next_id == dtoks[d]) {
                        ++acc;
                        history.push_back(next_id);
                    } else {
                        session->session.set_pos(pos0 + 1 + d);
                        hidden_slot = d;
                        break;
                    }
                }
                if (done) break;
                if (acc == nd) {
                    hidden_slot = nd;
                    if (engine->tokenizer.is_stop_token(tnext[nd])) {
                        session->session.set_pos(pos0 + M);
                        break;
                    }
                    if (generated < max_tokens) {
                        next_id = tnext[nd];
                        if (!emit(next_id)) break;
                    }
                }
            } else {
                history.push_back(cur);
                next_id = engine->engine.decode_step(session->session, cur, sp);
                hidden_slot = 0;
                if (engine->tokenizer.is_stop_token(next_id)) break;
                if (!emit(next_id)) break;
            }
        }
        std::string rem = dec.flush();
        if (cb && !rem.empty()) cb(rem.data(), rem.size(), -1, user_data);
        return generated;
    } catch (const std::exception &e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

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
                                 char *err_buf, size_t err_buf_len) {
    try {
        if (!engine || !session || !user_prompt) {
            write_err(err_buf, err_buf_len, "invalid arguments");
            return -1;
        }
        if (!image_path || image_path[0] == '\0') {
            return e2b_generate_chat(engine, session, system_prompt, user_prompt,
                                     max_tokens, samp, cb, user_data, err_buf, err_buf_len);
        }
        if (!engine->engine.has_vision()) {
            write_err(err_buf, err_buf_len, "vision encoder not loaded (set mmproj_path)");
            return -1;
        }
        const int tier = (vision_tokens > 0) ? vision_tokens : 280;
        if (!e2b::is_valid_vision_tokens(tier)) {
            write_err(err_buf, err_buf_len, "vision_tokens must be one of {70, 140, 280, 560, 1120}");
            return -1;
        }
        e2b_sampling_config_t sc = samp ? *samp : e2b_default_sampling_config();
        e2b::SamplingParams sp;
        sp.greedy = sc.greedy != 0;
        sp.temperature = sc.temperature;
        sp.top_k = sc.top_k;
        sp.top_p = sc.top_p;

        auto meta = engine->engine.vision().probe_image(image_path, tier);
        std::string ustr(user_prompt);
        std::string img_block = "<|image>";
        for (int s = 0; s < meta.n_soft_tokens; ++s) img_block += "<|image|>";
        img_block += "<image|>";
        size_t pos_tag = ustr.find("<|image|>");
        if (pos_tag != std::string::npos) {
            ustr.replace(pos_tag, 9, img_block);
        } else {
            ustr = img_block + ustr;
        }

        std::vector<e2b::ChatTurn> turns;
        if (system_prompt && system_prompt[0] != '\0') turns.push_back({"system", system_prompt});
        turns.push_back({"user", ustr});
        std::string prompt_str = e2b::Tokenizer::format_chat(turns, true, false);
        auto ids = engine->tokenizer.encode(prompt_str, false);

        constexpr int32_t kImageTokId = 258880;
        std::vector<int32_t> match_ids = ids;
        int span_start = -1, span_end = -1;
        int slot = 0;
        for (int i = 0; i < int(ids.size()); ++i) {
            if (ids[size_t(i)] == kImageTokId) {
                if (span_start < 0) span_start = i;
                span_end = i + 1;
                match_ids[size_t(i)] = e2b::VisionEncoder::pseudo_token_id(meta.image_key_hash, slot++);
            }
        }

        int32_t next_id = -1;
        const int cur_pos = session->session.pos();
        const auto &cur_toks = session->session.tokens();
        int prefix_skip = 0;
        if (cur_pos > 0 && cur_pos <= int(match_ids.size()) && int(cur_toks.size()) >= cur_pos &&
            std::equal(cur_toks.begin(), cur_toks.begin() + cur_pos, match_ids.begin())) {
            prefix_skip = cur_pos;
        } else if (cur_pos != 0) {
            session->session.reset();
        }

        if (prefix_skip == int(ids.size()) && sp.greedy && session->session.has_last_state()) {
            next_id = session->session.last_greedy_id();
        } else {
            if (prefix_skip == int(ids.size())) {
                session->session.reset();
                prefix_skip = 0;
            }
            e2b::VisionEncodeResult vres{};
            bool encoded = false;
            if (span_end > prefix_skip) {
                vres = engine->engine.encode_image(image_path, tier);
                encoded = true;
            }
            std::vector<int32_t> suffix(ids.begin() + prefix_skip, ids.end());
            e2b::MultimodalPrefill mm;
            mm.token_embeds.assign(suffix.size(), nullptr);
            mm.record_ids.assign(match_ids.begin() + prefix_skip, match_ids.end());
            if (encoded) {
                for (int i = 0; i < int(suffix.size()); ++i) {
                    int abs_i = prefix_skip + i;
                    if (ids[size_t(abs_i)] == kImageTokId) {
                        int s_idx = abs_i - span_start;
                        mm.token_embeds[size_t(i)] = vres.embeddings.data() + size_t(s_idx) * 1536;
                    }
                }
            }
            next_id = engine->engine.prefill(session->session, suffix, sp, true, nullptr, nullptr, &mm);
        }

        if (max_tokens <= 0 || engine->tokenizer.is_stop_token(next_id)) return 0;

        e2b::Utf8StreamDecoder dec(engine->tokenizer, true);
        std::vector<int32_t> history = ids;
        int generated = 0;
        auto emit = [&](int32_t tid) -> bool {
            ++generated;
            std::string piece = dec.push(tid);
            if (cb && !piece.empty()) {
                if (cb(piece.data(), piece.size(), tid, user_data) != 0) return false;
            }
            return true;
        };
        if (!emit(next_id)) return generated;
        const int raw_draft_k = (sc.draft_k < 0) ? (engine->engine.has_assistant() ? 2 : 0) : sc.draft_k;
        const int clamped_draft_k = std::max(0, std::min(raw_draft_k, 2));
        int hidden_slot = 0;
        while (generated < max_tokens && session->session.pos() < session->session.max_context()) {
            int32_t cur = next_id;
            int32_t dtoks[2]{};
            int nd = 0;
            const int rem_out = max_tokens - generated;
            const int rem_ctx = session->session.max_context() - session->session.pos();
            if (engine->engine.has_assistant() && clamped_draft_k > 0 && sp.greedy) {
                const int k_eff = std::max(0, std::min({clamped_draft_k, rem_out - 1, rem_ctx - 1}));
                if (k_eff > 0) nd = engine->engine.draft_assistant(session->session, cur, hidden_slot,
                                                                   k_eff, dtoks, 4.0f, &history);
            }
            if (nd > 0) {
                int M = 1 + nd;
                int32_t batch[3] = {cur, dtoks[0], dtoks[1]};
                int32_t tnext[3]{};
                int pos0 = session->session.pos();
                engine->engine.verify_step(session->session, batch, M, sp, tnext);
                history.push_back(cur);
                int acc = 0;
                bool done = false;
                for (int d = 0; d < nd; ++d) {
                    if (engine->tokenizer.is_stop_token(tnext[d])) {
                        session->session.set_pos(pos0 + 1 + d);
                        hidden_slot = d;
                        done = true;
                        break;
                    }
                    next_id = tnext[d];
                    if (!emit(next_id) || generated >= max_tokens) {
                        session->session.set_pos(pos0 + 1 + d);
                        hidden_slot = d;
                        done = true;
                        break;
                    }
                    if (next_id == dtoks[d]) {
                        ++acc;
                        history.push_back(next_id);
                    } else {
                        session->session.set_pos(pos0 + 1 + d);
                        hidden_slot = d;
                        break;
                    }
                }
                if (done) break;
                if (acc == nd) {
                    hidden_slot = nd;
                    if (engine->tokenizer.is_stop_token(tnext[nd])) {
                        session->session.set_pos(pos0 + M);
                        break;
                    }
                    if (generated < max_tokens) {
                        next_id = tnext[nd];
                        if (!emit(next_id)) break;
                    }
                }
            } else {
                history.push_back(cur);
                next_id = engine->engine.decode_step(session->session, cur, sp);
                hidden_slot = 0;
                if (engine->tokenizer.is_stop_token(next_id)) break;
                if (!emit(next_id)) break;
            }
        }
        std::string rem = dec.flush();
        if (cb && !rem.empty()) cb(rem.data(), rem.size(), -1, user_data);
        return generated;
    } catch (const std::exception &e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

}  // extern "C"
