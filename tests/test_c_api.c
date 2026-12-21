#include <stdio.h>
#include "e2b/c_api.h"

static int on_token(const char *piece, size_t len, int32_t token_id, void *user_data) {
    (void)token_id;
    (void)user_data;
    fwrite(piece, 1, len, stdout);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test_c_api <model.gguf>\n");
        return 1;
    }
    char err[256] = {0};
    e2b_engine_config_t ecfg = e2b_default_engine_config();
    ecfg.threads = 4;
    e2b_engine_t *eng = e2b_engine_create(argv[1], &ecfg, err, sizeof(err));
    if (!eng) {
        fprintf(stderr, "engine_create failed: %s\n", err);
        return 1;
    }
    e2b_session_config_t scfg = e2b_default_session_config();
    e2b_session_t *sess = e2b_session_create(eng, &scfg, err, sizeof(err));
    if (!sess) {
        fprintf(stderr, "session_create failed: %s\n", err);
        e2b_engine_destroy(eng);
        return 1;
    }
    e2b_sampling_config_t samp = e2b_default_sampling_config();
    int n = e2b_generate_chat(eng, sess, NULL, "Hello, Arduino!", 16, &samp, on_token, NULL, err, sizeof(err));
    printf("\n[c_api] generated=%d final_pos=%d\n", n, e2b_session_pos(sess));
    e2b_session_destroy(sess);
    e2b_engine_destroy(eng);
    return n > 0 ? 0 : 1;
}
