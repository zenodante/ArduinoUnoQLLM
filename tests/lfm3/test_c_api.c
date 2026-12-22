/* Pure C11 verification test for liblfm3.a C API (M6). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lfm3/c_api.h"

typedef struct {
    int count;
    int cancel_at;
    char buf[1024];
    size_t len;
} cb_state_t;

static int on_token(const char *piece, size_t len, int32_t token_id, void *ud) {
    (void)token_id;
    cb_state_t *st = (cb_state_t *)ud;
    if (st->len + len < sizeof(st->buf) - 1) {
        memcpy(st->buf + st->len, piece, len);
        st->len += len;
        st->buf[st->len] = '\0';
    }
    st->count++;
    if (st->cancel_at > 0 && st->count >= st->cancel_at) {
        return 1; /* early cancel */
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test_lfm3_c_api <LFM3-1.7B-QAD-Q4_0.gguf>\n");
        return 1;
    }
    char err[256] = {0};
    lfm3_engine_config_t ecfg = lfm3_default_engine_config();
    ecfg.threads = 4;
    lfm3_engine_t *eng = lfm3_engine_create(argv[1], &ecfg, err, sizeof(err));
    if (!eng) {
        fprintf(stderr, "lfm3_engine_create failed: %s\n", err);
        return 1;
    }

    lfm3_session_config_t scfg = lfm3_default_session_config();
    scfg.kv_mode = 1; /* FP16 */
    lfm3_session_t *sess = lfm3_session_create(eng, &scfg, err, sizeof(err));
    if (!sess) {
        fprintf(stderr, "lfm3_session_create failed: %s\n", err);
        lfm3_engine_destroy(eng);
        return 1;
    }

    /* 1. Streaming chat generation */
    lfm3_sampling_config_t samp = lfm3_default_sampling_config();
    lfm3_gen_stats_t stats;
    cb_state_t st1;
    memset(&st1, 0, sizeof(st1));
    int n1 = lfm3_generate_chat(eng, sess, NULL, "你好，UNO Q！", 12, &samp, on_token, &st1, &stats, err, sizeof(err));
    if (n1 <= 0) {
        fprintf(stderr, "lfm3_generate_chat failed: %s\n", err);
        return 1;
    }
    printf("[C API] run1 gen=%d pos=%d text=\"%s\"\n", n1, lfm3_session_pos(sess), st1.buf);

    /* 2. Save & reload cache + snapshot restore */
    const char *cpath = "/tmp/test_lfm3_capi.lfm3kv";
    int saved = lfm3_session_save_cache(eng, sess, cpath, err, sizeof(err));
    if (saved != lfm3_session_pos(sess)) {
        fprintf(stderr, "lfm3_session_save_cache failed: %s\n", err);
        return 1;
    }
    lfm3_snapshot_t *snap = lfm3_session_snapshot(sess);
    if (!snap) { fprintf(stderr, "lfm3_session_snapshot failed\n"); return 1; }

    /* 3. Reset & cancel callback after 3 pieces */
    lfm3_session_reset(sess);
    cb_state_t st2;
    memset(&st2, 0, sizeof(st2));
    st2.cancel_at = 3;
    int n2 = lfm3_generate_chat(eng, sess, NULL, "你好，UNO Q！", 12, &samp, on_token, &st2, &stats, err, sizeof(err));
    if (n2 != 3) {
        fprintf(stderr, "early cancel expected 3 tokens, got %d\n", n2);
        return 1;
    }

    /* 4. Restore snapshot and load cache */
    if (lfm3_session_restore(sess, snap) != saved) {
        fprintf(stderr, "lfm3_session_restore pos mismatch\n");
        return 1;
    }
    lfm3_session_reset(sess);
    int loaded = lfm3_session_load_cache(eng, sess, cpath, err, sizeof(err));
    if (loaded != saved) {
        fprintf(stderr, "lfm3_session_load_cache failed: %s\n", err);
        return 1;
    }
    remove(cpath);

    lfm3_snapshot_destroy(snap);
    lfm3_session_destroy(sess);
    lfm3_engine_destroy(eng);
    printf("LFM3_C_API_PASS\n");
    return 0;
}
