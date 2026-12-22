#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "minicpm5/c_api.h"

static int on_token(const char *piece, size_t len, int32_t token_id, void *user_data) {
    (void)token_id;
    int *count = (int *)user_data;
    (*count)++;
    fwrite(piece, 1, len, stdout);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <MiniCPM5-2B-Q4_K_M.gguf>\n", argv[0]);
        return 2;
    }
    char err[256] = {0};
    minicpm5_engine_config_t ecfg = minicpm5_default_engine_config();
    ecfg.threads = 4;
    minicpm5_engine_t *eng = minicpm5_engine_create(argv[1], &ecfg, err, sizeof(err));
    if (!eng) {
        fprintf(stderr, "engine_create failed: %s\n", err);
        return 1;
    }
    minicpm5_session_config_t scfg = minicpm5_default_session_config();
    scfg.max_context = 512;
    minicpm5_session_t *sess = minicpm5_session_create(eng, &scfg, err, sizeof(err));
    if (!sess) {
        fprintf(stderr, "session_create failed: %s\n", err);
        minicpm5_engine_destroy(eng);
        return 1;
    }
    minicpm5_sampling_config_t samp = minicpm5_default_sampling_config();
    int cb_count = 0;
    printf("[C11 MiniCPM5 test] ");
    int gen = minicpm5_generate_chat(eng, sess, NULL, "Say OK in two words.", 16, &samp,
                                     on_token, &cb_count, err, sizeof(err));
    printf("\n");
    if (gen <= 0) {
        fprintf(stderr, "generate_chat failed (%d): %s\n", gen, err);
        minicpm5_session_destroy(sess);
        minicpm5_engine_destroy(eng);
        return 1;
    }
    const char *kv_path = "/tmp/test_minicpm5_capi.kv";
    int saved = minicpm5_session_save_kv(eng, sess, kv_path, err, sizeof(err));
    if (saved <= 0) {
        fprintf(stderr, "save_kv failed: %s\n", err);
        return 1;
    }
    minicpm5_session_reset(sess);
    int loaded = minicpm5_session_load_kv(eng, sess, kv_path, err, sizeof(err));
    if (loaded != saved || minicpm5_session_pos(sess) != saved) {
        fprintf(stderr, "load_kv mismatch: saved=%d loaded=%d pos=%d err=%s\n",
                saved, loaded, minicpm5_session_pos(sess), err);
        return 1;
    }
    printf("[C11 MiniCPM5 test] PASS gen=%d kv_roundtrip=%d\n", gen, loaded);
    minicpm5_session_destroy(sess);
    minicpm5_engine_destroy(eng);
    return 0;
}
