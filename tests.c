#define main bonsai_main
#include "bonsai.c"
#undef main
#include "words.h"
#include <ctype.h>
#include <strings.h>

enum { WIDTH = 1024, OUTS = 301, ROWS = 7, SAMPLES = 6, DRAWS = 600,
       SMALLEST = 64, CHUNKED = 136, THREADED = 40, GREEDY = 12 };

static const char * const story =
    "The lighthouse keeper wrote one line in the log every night. The "
    "wind came from the west, the lamp burned clean, and the ships passed "
    "far out beyond the reef. In the spring a storm broke two panes of "
    "the lantern room, and the keeper climbed the iron stair with glass, "
    "putty and a lamp of his own. He worked until the sun came up over "
    "the water. Then he wrote the line, as he did every night, and went "
    "down to sleep. Years later a child found the logs in a crate and "
    "read them all, one line at a time, and learned the names of the "
    "winds, the ships and the stars that the keeper had counted.";

struct owner {
    int8_t b;
    int8_t n;
};

struct kernel {
    struct llm * m;
    struct owner owner[BLOCK];
    uint8_t * w;
    float * x;
    float * ref;
    float * out;
};

struct model {
    struct llm * m;
    const char * path;
    float * logits;
    float * other;
    int32_t * ids;
};

struct collect {
    struct bytes text;
    int32_t calls;
    int32_t stop;
};

struct unit {
    const char * name;
    bool (* run)(struct kernel * k);
};

struct check {
    const char * name;
    bool (* run)(struct model * t);
};

static uint32_t next_random(uint64_t * seed) {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    return (uint32_t)(*seed >> 32);
}

static float gap(const float * a, const float * b, int32_t n) {
    double worst = 0.0;
    double scale = 1e-9;
    for (int32_t i = 0; i < n; i++) {
        worst = fmax(worst, fabs((double)a[i] - (double)b[i]));
        scale = fmax(scale, fabs((double)b[i]));
    }
    return (float)(worst / scale);
}

static int32_t argmax(const float * x, int32_t n) {
    int32_t best = 0;
    for (int32_t i = 1; i < n; i++) {
        best = x[i] > x[best] ? i : best;
    }
    return best;
}

static int32_t owners_build(struct owner * owner) {
    int32_t hits[BLOCK] = { 0 };
    int32_t once = 0;
    for (int32_t b = 0; b < PACKED; b++) {
        for (int32_t n = 0; n < (b < 24 ? 5 : 4); n++) {
            const int32_t p = trit_position(b, n);
            if (p >= 0 && p < BLOCK) {
                hits[p]++;
                owner[p] = (struct owner){ .b = (int8_t)b, .n = (int8_t)n };
            }
        }
    }
    for (int32_t p = 0; p < BLOCK; p++) {
        once += hits[p] == 1 ? 1 : 0;
    }
    return once;
}

static float trit_reference(uint8_t byte, int32_t n) {
    const int32_t pow3[5] = { 81, 27, 9, 3, 1 };
    const int32_t v = (int32_t)byte * 243 / 256;
    return (float)(v / pow3[n] % 3) - 1.0f;
}

static void ternary_fill(uint8_t * w, int32_t blocks, uint64_t * seed) {
    for (int32_t k = 0; k < blocks; k++) {
        uint8_t * block = w + (size_t)k * BLOCK_BYTES;
        const _Float16 scale = (_Float16)(0.5f +
                               (float)(next_random(seed) % 1000) / 1000.0f);
        for (int32_t b = 0; b < PACKED; b++) {
            block[b] = (uint8_t)(((next_random(seed) % 243) * 256 + 242) /
                                 243);
        }
        memcpy(block + PACKED, &scale, sizeof scale);
    }
}

static void reference_row(float * out, const struct owner * owner,
                          const uint8_t * row, int32_t width) {
    for (int32_t i = 0; i < width; i++) {
        const uint8_t * block = row + (size_t)(i / BLOCK) * BLOCK_BYTES;
        const struct owner o = owner[i % BLOCK];
        out[i] = trit_reference(block[o.b], o.n) * block_scale(block);
    }
}

static void reference_product(struct kernel * k) {
    const size_t bytes = (size_t)(WIDTH / BLOCK) * BLOCK_BYTES;
    float * row = malloc((size_t)WIDTH * sizeof(float));
    for (int32_t o = 0; row != NULL && o < OUTS; o++) {
        reference_row(row, k->owner, k->w + (size_t)o * bytes, WIDTH);
        for (int32_t r = 0; r < ROWS; r++) {
            double sum = 0.0;
            for (int32_t i = 0; i < WIDTH; i++) {
                sum += (double)row[i] * (double)k->x[r * WIDTH + i];
            }
            k->ref[r * OUTS + o] = (float)sum;
        }
    }
    free(row);
}

static struct llm * fake_open(int32_t threads) {
    struct llm * m = calloc(1, sizeof *m);
    trits_build(m);
    m->vocab = SAMPLES;
    m->random = 0x9E3779B97F4A7C15ull;
    m->picks = malloc(SAMPLES * sizeof(struct pick));
    m->logits = calloc(SAMPLES, sizeof(float));
    m->quant = malloc((size_t)WIDTH / BLOCK * sizeof(struct quant));
#ifdef BLAS
    m->slab = malloc((size_t)SLAB * WIDTH * sizeof(float));
#endif
    pool_open(m, threads);
    return m;
}

static void kernel_open(struct kernel * k) {
    uint64_t seed = 0x2545F4914F6CDD1Dull;
    const size_t blocks = (size_t)OUTS * (WIDTH / BLOCK);
    k->m = fake_open(4);
    k->w = malloc(blocks * BLOCK_BYTES);
    k->x = malloc((size_t)ROWS * WIDTH * sizeof(float));
    k->ref = malloc((size_t)ROWS * OUTS * sizeof(float));
    k->out = malloc((size_t)ROWS * OUTS * sizeof(float));
    owners_build(k->owner);
    ternary_fill(k->w, (int32_t)blocks, &seed);
    for (int32_t i = 0; i < ROWS * WIDTH; i++) {
        k->x[i] = (float)(next_random(&seed) % 2001) / 1000.0f - 1.0f;
    }
    reference_product(k);
}

static void kernel_close(struct kernel * k) {
    llm_close(k->m);
    free(k->w);
    free(k->x);
    free(k->ref);
    free(k->out);
}

static float product_gap(struct kernel * k, int32_t rows, bool slab) {
    float * kept = k->m->slab;
    k->m->slab = slab ? kept : NULL;
    quantize(k->m, k->x, rows, WIDTH);
    matmul(k->m, k->out, k->w, k->x, rows, OUTS, WIDTH);
    k->m->slab = kept;
    return gap(k->out, k->ref, rows * OUTS);
}

static bool trit_positions_cover_the_block_once(struct kernel * k) {
    struct owner owner[BLOCK];
    (void)k;
    return owners_build(owner) == BLOCK;
}

static bool trit_table_decodes_base_three_digits(struct kernel * k) {
    int32_t wrong = 0;
    for (int32_t v = 0; v < 243; v++) {
        const uint8_t byte = (uint8_t)((v * 256 + 242) / 243);
        for (int32_t n = 0; n < 5; n++) {
            wrong += k->m->trit[n][byte] == trit_reference(byte, n) ? 0 : 1;
        }
    }
    return wrong == 0;
}

static bool decode_row_matches_reference(struct kernel * k) {
    return product_gap(k, 1, false) < 1e-2f;
}

static bool prefill_tiles_match_reference(struct kernel * k) {
    return product_gap(k, ROWS, false) < 1e-5f;
}

#ifdef BLAS
static bool prefill_slabs_match_reference(struct kernel * k) {
    return product_gap(k, ROWS, true) < 1e-5f;
}
#endif

static bool rotation_round_trips(struct kernel * k) {
    struct llm * m = k->m;
    uint64_t seed = 7;
    float x[256];
    float y[256];
    float z[256];
    m->had = 128;
    m->widths[0] = 256;
    m->width_count = 1;
    m->sign_count = 256;
    m->signs = malloc(256 * sizeof(float));
    for (int32_t i = 0; i < 256; i++) {
        m->signs[i] = next_random(&seed) % 2 == 0 ? 1.0f : -1.0f;
        x[i] = (float)(next_random(&seed) % 2001) / 1000.0f - 1.0f;
    }
    rotate(m, y, x, 256, false);
    rotate(m, z, y, 256, true);
    return gap(z, x, 256) < 1e-5f &&
           fabsf(sqrtf(dot(y, y, 256)) - sqrtf(dot(x, x, 256))) < 1e-3f;
}

static void count_items(struct llm * m, const void * job, int32_t begin,
                        int32_t end) {
    int32_t * hits = (int32_t *)(uintptr_t)job;
    (void)m;
    for (int32_t i = begin; i < end; i++) {
        hits[i]++;
    }
}

static bool pool_runs_each_item_once(struct kernel * k) {
    enum { ITEMS = 10007 };
    static int32_t hits[ITEMS];
    int32_t once = 0;
    parallel(k->m, count_items, hits, ITEMS, (int64_t)SMALL * 16);
    parallel(k->m, count_items, hits, ITEMS, 1);
    for (int32_t i = 0; i < ITEMS; i++) {
        once += hits[i] == 2 ? 1 : 0;
    }
    return k->m->pool.count == 4 && once == ITEMS;
}

static bool sample_greedy_takes_argmax(struct kernel * k) {
    const float logits[SAMPLES] = { 0.0f, 1.0f, 5.0f, 2.0f, 4.9f, -1.0f };
    return llm_sample(k->m, logits, 0.0f, 0.9f, 0) == 2;
}

static int32_t distinct_draws(struct llm * m, const float * logits,
                              float top_p, int32_t top_k) {
    int32_t seen[SAMPLES] = { 0 };
    int32_t count = 0;
    for (int32_t i = 0; i < DRAWS; i++) {
        seen[llm_sample(m, logits, 1.0f, top_p, top_k)]++;
    }
    for (int32_t i = 0; i < SAMPLES; i++) {
        count += seen[i] > 0 ? 1 : 0;
    }
    return count;
}

static bool sample_top_k_keeps_k_tokens(struct kernel * k) {
    const float flat[SAMPLES] = { 0 };
    const float two[SAMPLES] = { 0.0f, 0.0f, 9.0f, 9.0f, 0.0f, 0.0f };
    return distinct_draws(k->m, flat, 1.0f, 0) == SAMPLES &&
           distinct_draws(k->m, flat, 1.0f, 3) == 3 &&
           distinct_draws(k->m, two, 1.0f, 1) == 1 &&
           distinct_draws(k->m, two, 0.0f, 2) == 2;
}

static bool sample_top_p_cuts_the_tail(struct kernel * k) {
    const float logits[SAMPLES] = { 0.0f, 0.0f, 6.0f, 0.0f, 0.0f, 0.0f };
    const float flat[SAMPLES] = { 0 };
    return distinct_draws(k->m, logits, 0.5f, 0) == 1 &&
           distinct_draws(k->m, flat, 0.5f, 0) == 3;
}

static bool penalties_follow_their_formulas(struct kernel * k) {
    const int32_t counts[SAMPLES] = { 1, 1, 0, 2, 0, 0 };
    const float before[SAMPLES] = { 2.0f, -2.0f, 1.0f, 0.0f, 3.0f, 0.0f };
    const float after[SAMPLES] = { 0.25f, -4.75f, 1.0f, -1.0f, 3.0f, 0.0f };
    const struct llm_reply r = { .repetition_penalty = 2.0f,
                                 .presence_penalty = 0.5f,
                                 .frequency_penalty = 0.25f };
    const struct llm_reply none = { .repetition_penalty = 0.0f };
    memcpy(k->m->logits, before, sizeof before);
    penalize(k->m, &none, counts);
    const bool kept = memcmp(k->m->logits, before, sizeof before) == 0;
    penalize(k->m, &r, counts);
    return kept && gap(k->m->logits, after, SAMPLES) < 1e-6f;
}

static bool utf8_whole_holds_back_cut_characters(struct kernel * k) {
    const struct { const char * text; size_t whole; } cases[] = {
        { "", 0 }, { "abc", 3 }, { "a\xC3", 1 }, { "a\xC3\xA9", 3 },
        { "a\xE2\x82", 1 }, { "a\xE2\x82\xAC", 4 }, { "\xF0\x9F\x98", 0 },
        { "\xF0\x9F\x98\x80", 4 }, { "\xF0\x9F\x98\x80" "b", 5 }
    };
    int32_t right = 0;
    (void)k;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        right += utf8_whole(cases[i].text, strlen(cases[i].text)) ==
                 cases[i].whole ? 1 : 0;
    }
    return right == (int32_t)(sizeof cases / sizeof cases[0]);
}

static bool bytes_grow_and_stay_terminated(struct kernel * k) {
    struct bytes b = { 0 };
    char line[100];
    (void)k;
    memset(line, 'x', sizeof line);
    for (int32_t i = 0; i < 1000; i++) {
        bytes_push(&b, line, sizeof line);
    }
    const bool grown = b.length == 100000 && b.capacity > b.length &&
                       b.data[b.length] == 0 && strlen(b.data) == b.length;
    free(b.data);
    return grown;
}

static bool text_equals(void (* fill)(struct bytes *, const char *,
                                      const char *, const char *),
                        const char * body, const char * key,
                        const char * want) {
    struct bytes out = { 0 };
    fill(&out, body, body + strlen(body), key);
    const bool same = out.data != NULL && strcmp(out.data, want) == 0;
    free(out.data);
    return same;
}

static bool json_reads_members_numbers_and_flags(struct kernel * k) {
    const char * body = "{\"a\": \"x\\\"}{\", \"b\": {\"c\": [1, {\"d\": 2}]},"
                        " \"n\": -2.5, \"t\": true, \"f\": false}";
    const char * end = body + strlen(body);
    const char * b = json_member(body, end, "b");
    (void)k;
    return json_number(body, end, "n", 0.0f) == -2.5f &&
           json_number(body, end, "a", 7.0f) == 7.0f &&
           json_number(body, end, "missing", 7.0f) == 7.0f &&
           json_true(body, end, "t") && !json_true(body, end, "f") &&
           !json_true(body, end, "n") && b != NULL && *b == '{' &&
           json_member(b, end, "c") != NULL &&
           *json_member(b, end, "c") == '[' &&
           json_member(body, end, "d") == NULL &&
           text_equals(field_text, body, "a", "x\"}{");
}

static bool json_unescapes_text(struct kernel * k) {
    const char * body = "{\"s\": \"caf\\u00e9 \\ud83d\\ude00\\n\\t\\\\\"}";
    (void)k;
    return text_equals(field_text, body, "s",
                       "caf\xC3\xA9 \xF0\x9F\x98\x80\n\t\\");
}

static bool json_escapes_text(struct kernel * k) {
    const char * text = "q\"b\\n\n\x01\xC3\xA9";
    struct bytes out = { 0 };
    (void)k;
    json_escape(&out, text, strlen(text));
    const bool same = out.data != NULL &&
                      strcmp(out.data, "q\\\"b\\\\n\\n\\u0001\xC3\xA9") == 0;
    free(out.data);
    return same;
}

static bool messages_read_roles_and_contents(struct kernel * k) {
    const char * body = "{\"model\": \"x\", \"messages\": ["
                        "{\"role\": \"system\", \"content\": \"be [brief]\"},"
                        " {\"content\": \"a\\nb\", \"role\": \"user\"}]}";
    const char * end = body + strlen(body);
    struct bytes fields[4] = { 0 };
    const int32_t read = messages_read(fields, body, end, 2);
    const bool right = read == 2 && strcmp(fields[0].data, "system") == 0 &&
                       strcmp(fields[1].data, "user") == 0 &&
                       strcmp(fields[2].data, "be [brief]") == 0 &&
                       strcmp(fields[3].data, "a\nb") == 0;
    (void)k;
    for (int32_t i = 0; i < 4; i++) {
        free(fields[i].data);
    }
    return right;
}

static bool request_of(const char * wire, struct request * r) {
    int pair[2] = { -1, -1 };
    const bool opened = socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0;
    const bool sent = opened && send_all(pair[0], wire, strlen(wire));
    if (opened) {
        shutdown(pair[0], SHUT_WR);
    }
    const bool read = sent && request_read(pair[1], r);
    if (opened) {
        close(pair[0]);
        close(pair[1]);
    }
    return read;
}

static bool request_read_parses_and_refuses(struct kernel * k) {
    struct request good = { 0 };
    struct request cut = { 0 };
    struct request huge = { 0 };
    const bool parsed = request_of("POST /v1/chat HTTP/1.1\r\nHost: x\r\n"
                                   "content-length: 5\r\n\r\nhello", &good);
    const bool whole = parsed && strcmp(good.method, "POST") == 0 &&
                       strcmp(good.path, "/v1/chat") == 0 &&
                       good.body.length == 5 &&
                       memcmp(good.body.data, "hello", 5) == 0;
    const bool short_refused = !request_of("POST / HTTP/1.1\r\n"
        "Content-Length: 10\r\n\r\nhello", &cut);
    const bool huge_refused = !request_of("POST / HTTP/1.1\r\n"
        "Content-Length: 99999999999\r\n\r\n", &huge) &&
        !request_of("POST / HTTP/1.1\r\nContent-Length: 3\r\n\r\nhello",
                    &huge);
    (void)k;
    free(good.body.data);
    free(cut.body.data);
    free(huge.body.data);
    return whole && short_refused && huge_refused;
}

static int route_status(struct llm * m, const char * method,
                        const char * path, const char * body, char * reply,
                        size_t capacity) {
    struct server s = { .m = m };
    struct request r = { 0 };
    int pair[2] = { -1, -1 };
    const bool opened = socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0;
    int status = 0;
    snprintf(r.method, sizeof r.method, "%s", method);
    snprintf(r.path, sizeof r.path, "%s", path);
    bytes_add(&r.body, body);
    if (opened) {
        status = route(&s, pair[0], &r);
        shutdown(pair[0], SHUT_WR);
        const ssize_t n = read(pair[1], reply, capacity - 1);
        reply[n > 0 ? n : 0] = 0;
        close(pair[0]);
        close(pair[1]);
    }
    free(r.body.data);
    return status;
}

static bool routes_answer_models_and_not_found(struct kernel * k) {
    char models[1024];
    char missing[1024];
    (void)k;
    return route_status(NULL, "GET", "/v1/models", "", models,
                        sizeof models) == 200 &&
           strstr(models, "\"bonsai\"") != NULL &&
           route_status(NULL, "GET", "/nope", "", missing,
                        sizeof missing) == 404 &&
           strstr(missing, "404") != NULL;
}

static size_t gguf_build(uint8_t * out, uint32_t type, uint64_t size) {
    size_t at = 0;
    const uint32_t version = 3;
    const uint64_t tensors = 0;
    const uint64_t pairs = 1;
    const uint64_t key = 4;
    memcpy(out + at, "GGUF", 4);
    at += 4;
    memcpy(out + at, &version, 4);
    at += 4;
    memcpy(out + at, &tensors, 8);
    at += 8;
    memcpy(out + at, &pairs, 8);
    at += 8;
    memcpy(out + at, &key, 8);
    memcpy(out + at + 8, "name", 4);
    memcpy(out + at + 12, &type, 4);
    at += 16;
    memcpy(out + at, &size, 8);
    at += 8;
    memset(out + at, 'a', 3);
    return at + 3;
}

static bool gguf_valid_of(uint8_t * file, size_t size) {
    struct llm m = { .file = file, .size = size };
    return gguf_valid(&m);
}

static bool gguf_valid_refuses_cut_and_lying_files(struct kernel * k) {
    uint8_t file[64];
    const size_t size = gguf_build(file, STRING, 3);
    int32_t cut = 0;
    (void)k;
    for (size_t n = 24; n < size; n++) {
        cut += gguf_valid_of(file, n) ? 0 : 1;
    }
    const bool whole = gguf_valid_of(file, size);
    gguf_build(file, STRING, UINT64_MAX / 2);
    const bool lying = !gguf_valid_of(file, size);
    gguf_build(file, ARRAY, 0);
    const uint32_t element = I32;
    const uint64_t count = UINT64_MAX / 8;
    memcpy(file + 40, &element, 4);
    memcpy(file + 44, &count, 8);
    const bool array = !gguf_valid_of(file, 52);
    return whole && cut == (int32_t)size - 24 && lying && array;
}

static size_t array_put(uint8_t * at, uint32_t type, uint64_t count) {
    memcpy(at, &type, 4);
    memcpy(at + 4, &count, 8);
    return 12;
}

static bool gguf_valid_refuses_deep_arrays(struct kernel * k) {
    const size_t depths[] = { NEST, NEST + 1, 1 << 20 };
    int32_t valid = 0;
    uint8_t * file = calloc(1, 64 + (depths[2] + 1) * 12);
    (void)k;
    for (size_t i = 0; file != NULL && i < 3; i++) {
        size_t at = gguf_build(file, ARRAY, 0) - 11;
        for (size_t n = 1; n < depths[i]; n++) {
            at += array_put(file + at, ARRAY, 1);
        }
        at += array_put(file + at, I32, 0);
        valid = valid * 2 + (gguf_valid_of(file, at) ? 1 : 0);
    }
    free(file);
    return valid == 4;
}

static bool small_integers_keep_their_sign(struct kernel * k) {
    const uint8_t ones[8] = { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                              0xFF };
    (void)k;
    return number(ones, 0) == 255.0 && number(ones, 1) == -1.0 &&
           number(ones, 2) == 65535.0 && number(ones, 3) == -1.0 &&
           number(ones, I32) == -1.0;
}

static bool scalars_past_int32_are_refused(struct kernel * k) {
    const double values[] = { 1e30, -1e30, NAN, 2147483648.0 };
    const char * key = "qwen35.block_count";
    int32_t refused = 0;
    (void)k;
    for (size_t i = 0; i < sizeof values / sizeof values[0]; i++) {
        struct llm m = { .cursor = (const uint8_t *)&values[i] };
        scalar_read(&m, (const uint8_t *)key, strlen(key), 12);
        refused += m.layers == -1 ? 1 : 0;
    }
    return refused == 4;
}

static bool arrays_of_another_type_are_refused(struct kernel * k) {
    void (* const readers[])(struct llm *) = { tokens_read, merges_read,
        types_read, widths_read, signs_read };
    uint8_t file[256] = { 0 };
    int32_t refused = 0;
    (void)k;
    for (size_t i = 0; i < sizeof readers / sizeof readers[0]; i++) {
        struct llm m = { .cursor = file };
        array_put(file, i < 2 ? I32 : STRING, 2);
        readers[i](&m);
        refused += m.faults == 1 && m.vocab == 0 && m.type_count == 0 &&
                   m.width_count == 0 && m.sign_count == 0 ? 1 : 0;
        table_close(&m.vocabulary);
        table_close(&m.merges);
        free(m.token_text);
        free(m.token_size);
        free(m.token_type);
        free(m.signs);
    }
    return refused == 5;
}

static bool table_open_refuses_too_many_keys(struct kernel * k) {
    const uint64_t counts[] = { 1ull << 31, UINT64_MAX };
    int32_t refused = 0;
    (void)k;
    for (size_t i = 0; i < 2; i++) {
        struct table t = { 0 };
        refused += table_open(&t, counts[i]) ? 0 : 1;
        table_close(&t);
    }
    return refused == 2;
}

static struct llm config_of(float * signs, const uint8_t ** keys) {
    const struct llm m = { .layers = 4, .dim = 128, .ffn = 128, .heads = 8,
        .groups = 4, .head = 16, .rot = 8, .dstate = 8, .scans = 4,
        .vheads = 16, .kernel = 4, .interval = 4, .context = 4096,
        .had = 128, .rope_base = 1e6f, .eps = 1e-6f, .vocab = 2,
        .type_count = 2, .widths = { 128 }, .width_count = 1,
        .signs = signs, .sign_count = 128, .merges = { .key = keys } };
    return m;
}

static bool config_refuses_shapes_that_do_not_fit(struct kernel * k) {
    float signs[128] = { 0 };
    const uint8_t * keys[1] = { NULL };
    struct llm bad[10];
    int32_t refused = 0;
    (void)k;
    for (size_t i = 0; i < 10; i++) {
        bad[i] = config_of(signs, keys);
    }
    struct llm good = bad[0];
    config_derive(&good, 0);
    bad[0].had = 3;
    bad[0].dim = 384;
    bad[1].had = 96;
    bad[2].type_count = 1;
    bad[3].widths[1] = -128;
    bad[3].width_count = 2;
    bad[4].widths[1] = INT32_MAX;
    bad[4].widths[2] = INT32_MAX;
    bad[4].width_count = 3;
    bad[5].heads = 1 << 28;
    bad[6].vheads = 1 << 30;
    bad[7].dstate = 1 << 16;
    bad[7].vheads = 1 << 16;
    bad[8].dim = 1 << 30;
    bad[9].vheads = 0;
    for (size_t i = 0; i < 10; i++) {
        config_derive(&bad[i], 0);
        refused += config_valid(&bad[i]) ? 0 : 1;
    }
    return config_valid(&good) && refused == 10;
}

static bool feed_refuses_a_count_past_int32(struct kernel * k) {
    const int32_t ids[2] = { 0, 1 };
    struct llm m = { .vocab = 2, .capacity = INT32_MAX,
                     .position = INT32_MAX - 1 };
    (void)k;
    return !llm_feed(&m, ids, 2, NULL) && m.position == INT32_MAX - 1;
}

static bool sample_without_a_pick_gives_a_token(struct kernel * k) {
    const float logits[SAMPLES] = { NAN, NAN, NAN, NAN, NAN, NAN };
    k->m->picks[0] = (struct pick){ .p = 1.0f, .id = -5 };
    return llm_sample(k->m, logits, 1.0f, 0.9f, 0) == 0;
}

static bool json_numbers_without_a_value_fall_back(struct kernel * k) {
    const char * body = "{\"a\": 1e999, \"b\": -1e999, \"c\": -nan, "
                        "\"d\": 2147483648, \"e\": -2147483648, "
                        "\"f\": 1e30, \"g\": 40.9}";
    const char * end = body + strlen(body);
    const char * keys[] = { "a", "b", "c", "d", "f", "missing" };
    int32_t fell = 0;
    (void)k;
    for (size_t i = 0; i < sizeof keys / sizeof keys[0]; i++) {
        fell += json_int(body, end, keys[i], 5) == 5 ? 1 : 0;
    }
    return fell == 6 && json_number(body, end, "a", 0.5f) == 0.5f &&
           json_number(body, end, "b", 0.5f) == 0.5f &&
           json_number(body, end, "c", 0.5f) == 0.5f &&
           json_number(body, end, "f", 0.5f) == 1e30f &&
           json_int(body, end, "e", 5) == INT32_MIN &&
           json_int(body, end, "g", 5) == 40;
}

static bool open_refuses_missing_and_bad_files(struct kernel * k) {
    const char * path = "tmp/tests-bad.gguf";
    FILE * file = fopen(path, "wb");
    const bool written = file != NULL &&
                         fwrite("GGUF\3\0\0\0garbage garbage garbage", 1, 32,
                                file) == 32;
    if (file != NULL) {
        fclose(file);
    }
    (void)k;
    return written && llm_open("tmp/tests-none.gguf", 0, 1) == NULL &&
           llm_open(path, 0, 1) == NULL;
}

static bool collect_sink(void * context, const char * text, int32_t length) {
    struct collect * c = context;
    bytes_push(&c->text, text, (size_t)length);
    c->calls++;
    return c->stop == 0 || c->calls < c->stop;
}

static struct llm_reply greedy_reply(struct collect * c, int32_t limit) {
    const struct llm_reply r = { .temperature = 0.0f,
                                 .repetition_penalty = 1.0f,
                                 .limit = limit, .sink = collect_sink,
                                 .context = c };
    return r;
}

static int32_t encoded(struct model * t, const char * text) {
    return llm_encode(t->m, text, t->ids, llm_capacity(t->m));
}

static bool logits_of(struct llm * m, const int32_t * ids, int32_t count,
                      int32_t step, float * logits) {
    int32_t at = 0;
    llm_reset(m);
    while (at < count &&
           llm_feed(m, ids + at, count - at < step ? count - at : step,
                    logits)) {
        at += step;
    }
    return at >= count;
}

static int32_t greedy(struct llm * m, float * logits, int32_t * out) {
    int32_t count = 0;
    int32_t token = llm_sample(m, logits, 0.0f, 0.0f, 0);
    while (count < GREEDY && !llm_end(m, token) &&
           llm_feed(m, &token, 1, logits)) {
        out[count++] = token;
        token = llm_sample(m, logits, 0.0f, 0.0f, 0);
    }
    return count;
}

static bool round_trip(struct model * t, const char * text) {
    char piece[PIECE];
    struct bytes back = { 0 };
    const int32_t count = encoded(t, text);
    bytes_add(&back, "");
    for (int32_t i = 0; i < count; i++) {
        bytes_push(&back, piece,
                   (size_t)llm_text(t->m, t->ids[i], piece, PIECE));
    }
    const bool same = count > 0 && strcmp(back.data, text) == 0;
    free(back.data);
    return same;
}

static bool encode_round_trips_text(struct model * t) {
    const char * texts[] = {
        "Hello, world!", "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82",
        "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E", "emoji \xF0\x9F\x98\x80 ok",
        "  two  spaces\n\nnew lines\ttab", "don't we'll I'm they've",
        "x = 3.14159 * 2; // 1234567", story
    };
    int32_t same = 0;
    for (size_t i = 0; i < sizeof texts / sizeof texts[0]; i++) {
        same += round_trip(t, texts[i]) ? 1 : 0;
    }
    return same == (int32_t)(sizeof texts / sizeof texts[0]);
}

static bool specials_encode_as_one_token(struct model * t) {
    char piece[PIECE];
    const bool start = encoded(t, "<|im_start|>") == 1;
    const bool end = encoded(t, "<|im_end|>") == 1 &&
                     llm_end(t->m, t->ids[0]);
    const bool think = encoded(t, "</think>") == 1 &&
                       llm_text(t->m, t->ids[0], piece, PIECE) == 8 &&
                       strcmp(piece, "</think>") == 0;
    return start && end && think;
}

static bool encode_counts_past_capacity(struct model * t) {
    int32_t ids[3] = { -7, -7, -7 };
    const int32_t count = llm_encode(t->m, story, ids, 2);
    return count > 2 && ids[2] == -7 && ids[0] >= 0;
}

static bool feed_refuses_bad_ids_and_overflow(struct model * t) {
    struct llm * m = llm_open(t->path, SMALLEST, 2);
    const int32_t bad[2] = { 1, -1 };
    const int32_t far[1] = { 1 << 30 };
    const int32_t count = m != NULL ? encoded(t, story) : 0;
    const bool refused = m != NULL && llm_capacity(m) == SMALLEST &&
                         !llm_feed(m, bad, 2, NULL) &&
                         !llm_feed(m, far, 1, NULL) &&
                         !llm_feed(m, t->ids, 0, NULL) &&
                         llm_position(m) == 0 && count > SMALLEST &&
                         llm_feed(m, t->ids, SMALLEST, NULL) &&
                         !llm_feed(m, t->ids, 1, NULL) &&
                         llm_position(m) == SMALLEST;
    llm_close(m);
    return refused;
}

static bool batch_and_step_agree(struct model * t) {
    const int32_t count = encoded(t, story);
    const int32_t vocab = llm_vocab(t->m);
    const bool fed = count >= CHUNKED &&
                     logits_of(t->m, t->ids, CHUNKED, CHUNKED, t->logits) &&
                     logits_of(t->m, t->ids, CHUNKED, 1, t->other);
    return fed && argmax(t->logits, vocab) == argmax(t->other, vocab) &&
           gap(t->logits, t->other, vocab) < 0.02f;
}

#ifdef BLAS
static bool slabs_and_tiles_agree(struct model * t) {
    float * kept = t->m->slab;
    const int32_t vocab = llm_vocab(t->m);
    const bool slabs = encoded(t, story) > THREADED &&
                       logits_of(t->m, t->ids, THREADED, THREADED,
                                 t->logits);
    t->m->slab = NULL;
    const bool tiles = logits_of(t->m, t->ids, THREADED, THREADED, t->other);
    t->m->slab = kept;
    return slabs && tiles && argmax(t->logits, vocab) ==
           argmax(t->other, vocab) && gap(t->logits, t->other, vocab) < 0.01f;
}
#endif

static bool one_thread_and_many_agree(struct model * t) {
    struct llm * one = llm_open(t->path, THREADED + 1, 1);
    const int32_t vocab = llm_vocab(t->m);
    const bool fed = one != NULL && encoded(t, story) > THREADED &&
                     logits_of(one, t->ids, THREADED, THREADED, t->logits) &&
                     llm_feed(one, t->ids, 1, t->logits) &&
                     logits_of(t->m, t->ids, THREADED, THREADED, t->other) &&
                     llm_feed(t->m, t->ids, 1, t->other);
    llm_close(one);
    return fed && llm_threads(t->m) > 1 &&
           gap(t->logits, t->other, vocab) < 1e-4f;
}

static bool reset_repeats_greedy_text(struct model * t) {
    int32_t first[GREEDY] = { 0 };
    int32_t again[GREEDY] = { 0 };
    const int32_t count = encoded(t, "Once upon a time");
    const int32_t a = logits_of(t->m, t->ids, count, count, t->logits) ?
                      greedy(t->m, t->logits, first) : 0;
    const int32_t b = logits_of(t->m, t->ids, count, count, t->logits) ?
                      greedy(t->m, t->logits, again) : 0;
    return a == GREEDY && b == a &&
           memcmp(first, again, sizeof first) == 0;
}

static bool answered(struct llm * m, const char * question,
                     const char * answer) {
    struct collect c = { 0 };
    const struct llm_reply r = greedy_reply(&c, 48);
    const char * roles[] = { "user" };
    const char * contents[] = { question };
    llm_reset(m);
    const bool found = llm_chat(m, roles, contents, 1, &r) > 0 &&
                       c.text.data != NULL &&
                       strstr(c.text.data, answer) != NULL;
    free(c.text.data);
    return found;
}

static bool chat_answers_simple_questions(struct model * t) {
    return answered(t->m, "2+2=", "4") &&
           answered(t->m, "What is the capital of France?", "Paris");
}

static bool fed_starts(const struct llm * m, const char * const * roles,
                       const char * const * contents, int32_t count) {
    struct bytes next = { 0 };
    chat_render(&next, roles, contents, count, false);
    const bool prefix = m->fed.length < next.length &&
                        memcmp(m->fed.data, next.data, m->fed.length) == 0;
    free(next.data);
    return prefix;
}

static bool chat_reuses_the_prefix_of_a_follow_up(struct model * t) {
    struct collect c = { 0 };
    struct collect d = { 0 };
    const struct llm_reply r = greedy_reply(&c, 48);
    const struct llm_reply s = greedy_reply(&d, 48);
    const char * roles[] = { "user", "assistant", "user" };
    const char * contents[] = { "What is the capital of France?", "",
                                "And of Germany?" };
    llm_reset(t->m);
    const bool first = llm_chat(t->m, roles, contents, 1, &r) > 0;
    contents[1] = c.text.data;
    const bool prefix = first && fed_starts(t->m, roles, contents, 3);
    const int32_t before = llm_position(t->m);
    const bool second = prefix &&
                        llm_chat(t->m, roles, contents, 3, &s) > 0 &&
                        llm_position(t->m) > before &&
                        strstr(d.text.data, "Berlin") != NULL;
    free(c.text.data);
    free(d.text.data);
    return second;
}

static bool sink_refusal_stops_and_closes_the_turn(struct model * t) {
    struct collect c = { .stop = 1 };
    const struct llm_reply r = greedy_reply(&c, 48);
    const char * roles[] = { "user" };
    const char * contents[] = { "Tell me a long story about a cat." };
    llm_reset(t->m);
    const int32_t made = llm_chat(t->m, roles, contents, 1, &r);
    const char * tail = t->m->fed.data + t->m->fed.length - 11;
    const bool closed = t->m->fed.length > 11 &&
                        strcmp(tail, "<|im_end|>\n") == 0;
    free(c.text.data);
    return made >= 1 && made <= 2 && c.calls == 1 && closed;
}

static bool same_bytes(const struct bytes * a, const struct bytes * b) {
    return a->length == b->length && a->length > 0 &&
           memcmp(a->data, b->data, a->length) == 0;
}

static bool refused_chat_keeps_the_old_chat(struct model * t) {
    struct llm * m = llm_open(t->path, SMALLEST, 2);
    struct collect c = { 0 };
    struct bytes before = { 0 };
    const struct llm_reply r = greedy_reply(&c, 4);
    const char * roles[] = { "user" };
    const char * small[] = { "2+2=" };
    const char * large[] = { story };
    const bool chatted = m != NULL && llm_chat(m, roles, small, 1, &r) > 0;
    const int32_t position = chatted ? llm_position(m) : 0;
    if (chatted) {
        bytes_push(&before, m->fed.data, m->fed.length);
    }
    const bool kept = chatted && llm_chat(m, roles, large, 1, &r) == -1 &&
                      llm_position(m) == position &&
                      same_bytes(&m->fed, &before);
    free(before.data);
    free(c.text.data);
    llm_close(m);
    return kept;
}

static bool zero_character_in_a_message_is_refused(struct model * t) {
    char reply[4096];
    llm_reset(t->m);
    return route_status(t->m, "POST", "/v1/chat/completions",
                        "{\"messages\":[{\"role\":\"user\",\"content\":"
                        "\"What is the capital of France?\\u0000 And of "
                        "Germany?\"}],\"temperature\":0,\"max_tokens\":4,"
                        "\"stream\":true}", reply, sizeof reply) == 400 &&
           strstr(reply, "HTTP/1.1 400") == reply &&
           strstr(reply, "zero character") != NULL &&
           llm_position(t->m) == 0;
}

struct nested {
    struct llm * m;
    struct collect outer;
    struct collect inner;
    int32_t made;
};

static bool nested_sink(void * context, const char * text, int32_t length) {
    struct nested * n = context;
    const struct llm_reply r = greedy_reply(&n->inner, 4);
    const char * roles[] = { "user" };
    const char * contents[] = { "2+2=" };
    if (n->outer.calls == 0) {
        n->made = llm_chat(n->m, roles, contents, 1, &r);
    }
    return collect_sink(&n->outer, text, length);
}

static bool chat_inside_a_reply_is_refused(struct model * t) {
    struct nested n = { .m = t->m };
    struct llm_reply r = greedy_reply(NULL, 8);
    struct bytes want = { 0 };
    const char * roles[] = { "user" };
    const char * contents[] = { "What is the capital of France?" };
    r.sink = nested_sink;
    r.context = &n;
    llm_reset(t->m);
    const int32_t made = llm_chat(t->m, roles, contents, 1, &r);
    chat_render(&want, roles, contents, 1, false);
    bytes_push(&want, n.outer.text.data, n.outer.text.length);
    bytes_add(&want, "<|im_end|>\n");
    const bool kept = made > 0 && n.made == -1 && n.inner.calls == 0 &&
                      same_bytes(&t->m->fed, &want);
    free(want.data);
    free(n.outer.text.data);
    free(n.inner.text.data);
    return kept;
}

static bool think_budget_closes_and_answers(struct model * t) {
    struct collect c = { 0 };
    struct llm_reply r = greedy_reply(&c, 160);
    const char * roles[] = { "user" };
    const char * contents[] = { "What is 17 * 23? Show the steps." };
    r.think = true;
    r.think_hard = 24;
    llm_reset(t->m);
    const int32_t made = llm_chat(t->m, roles, contents, 1, &r);
    const char * close = c.text.data != NULL ?
                         strstr(c.text.data, out_of_time) : NULL;
    const char * answer = close != NULL ? close + strlen(out_of_time) : NULL;
    const bool closed = made > 24 && answer != NULL &&
                        strlen(answer) > 0 &&
                        strstr(answer, "</think>") == NULL;
    free(c.text.data);
    return closed;
}

static bool thought_stays_read_in_a_follow_up(struct model * t) {
    struct collect c = { 0 };
    struct collect d = { 0 };
    struct llm_reply r = greedy_reply(&c, 64);
    const struct llm_reply s = greedy_reply(&d, 8);
    const char * roles[] = { "user", "assistant", "user" };
    const char * contents[] = { "What is 17 * 23?", "", "Thanks." };
    r.think = true;
    r.think_hard = 24;
    llm_reset(t->m);
    const bool first = llm_chat(t->m, roles, contents, 1, &r) > 0;
    contents[1] = c.text.data != NULL ? c.text.data : "";
    const bool thought = first && strstr(contents[1], "</think>") != NULL;
    const bool kept = thought && fed_starts(t->m, roles, contents, 3) &&
                      llm_chat(t->m, roles, contents, 3, &s) > 0;
    free(c.text.data);
    free(d.text.data);
    return kept;
}

static bool state_save(struct model * t, const char * path) {
    struct collect c = { 0 };
    const struct llm_reply r = greedy_reply(&c, 1);
    const char * roles[] = { "system", "user" };
    const char * contents[] = { story, "Reply with exactly: ready" };
    llm_reset(t->m);
    const bool saved = llm_chat(t->m, roles, contents, 2, &r) >= 0 &&
                       llm_state_save(t->m, path, "rules");
    free(c.text.data);
    return saved;
}

static int32_t continued(struct llm * m, struct model * t, int32_t * out) {
    const int32_t count = llm_encode(m, "<|im_start|>user\nWhat did the "
                                     "keeper write?<|im_end|>\n"
                                     "<|im_start|>assistant\n<think>\n\n"
                                     "</think>\n\n",
                                     t->ids, llm_capacity(m));
    return llm_feed(m, t->ids, count, t->logits) ?
           greedy(m, t->logits, out) : 0;
}

static bool state_load_resumes_the_same_text(struct model * t) {
    const char * path = "tmp/tests-state.bin";
    int32_t first[GREEDY] = { 0 };
    int32_t again[GREEDY] = { 0 };
    const bool saved = state_save(t, path);
    const int32_t position = llm_position(t->m);
    const int32_t a = saved ? continued(t->m, t, first) : 0;
    struct llm * fresh = llm_open(t->path, llm_capacity(t->m), 0);
    const bool loaded = fresh != NULL &&
                        llm_state_load(fresh, path, "rules") &&
                        llm_position(fresh) == position &&
                        fresh->fed.length == t->m->fed.length &&
                        memcmp(fresh->fed.data, t->m->fed.data,
                               t->m->fed.length) == 0;
    const int32_t b = loaded ? continued(fresh, t, again) : 0;
    llm_close(fresh);
    return a > 0 && b == a && memcmp(first, again, sizeof first) == 0;
}

static bool state_load_refuses_and_keeps_the_model(struct model * t) {
    const char * path = "tmp/tests-state.bin";
    const char * cut = "tmp/tests-cut.bin";
    struct stat info = { 0 };
    const bool saved = state_save(t, path) && stat(path, &info) == 0;
    FILE * in = fopen(path, "rb");
    FILE * out = fopen(cut, "wb");
    char * copy = malloc((size_t)info.st_size);
    const bool copied = saved && in != NULL && out != NULL &&
        copy != NULL &&
        fread(copy, 1, (size_t)info.st_size, in) == (size_t)info.st_size &&
        fwrite(copy, 1, (size_t)info.st_size - 1, out) ==
        (size_t)info.st_size - 1;
    free(copy);
    if (in != NULL) {
        fclose(in);
    }
    if (out != NULL) {
        fclose(out);
    }
    const int32_t count = encoded(t, "Hello, bonsai.");
    const bool fed = logits_of(t->m, t->ids, count, count, t->logits);
    return copied && fed && !llm_state_load(t->m, path, "other") &&
           !llm_state_load(t->m, cut, "rules") &&
           !llm_state_load(t->m, "tmp/tests-none.bin", "rules") &&
           llm_position(t->m) == count;
}

static bool mark_pick_takes_the_first_mark_that_frees_enough(
    struct kernel * k) {
    const int32_t marks[4] = { 10, 30, 60, 90 };
    (void)k;
    return mark_pick(marks, 4, 120, 100) == 1 &&
           mark_pick(marks, 4, 120, 70) == 2 &&
           mark_pick(marks, 4, 120, 10) == 3 &&
           mark_pick(marks, 1, 120, 10) == 0 &&
           mark_pick(marks, 4, 50, 100) == 0;
}

static int32_t first_attention(const struct llm * m) {
    return m->interval - 1;
}

static bool key_laid(struct llm * m, const int32_t * ids, bool cut,
                     bool gapless, _Float16 * key) {
    const size_t row = (size_t)m->kv * sizeof(_Float16);
    llm_reset(m);
    const bool laid = llm_feed(m, ids, 40, NULL);
    if (laid && cut) {
        rows_cut(m, 8, 24);
        m->gap = gapless ? 0 : m->gap;
    }
    const bool fed = laid && llm_feed(m, ids + 40, 1, NULL);
    if (fed) {
        memcpy(key, m->layer[first_attention(m)].keys +
               (size_t)(m->position - 1) * m->kv, row);
    }
    return fed;
}

static bool cut_keeps_the_position_of_a_new_row(struct model * t) {
    const size_t row = (size_t)t->m->kv * sizeof(_Float16);
    _Float16 * plain = malloc(row);
    _Float16 * shifted = malloc(row);
    _Float16 * gapless = malloc(row);
    const bool ready = plain != NULL && shifted != NULL && gapless != NULL &&
                       encoded(t, story) > 40;
    const bool laid = ready && key_laid(t->m, t->ids, false, false, plain) &&
                      key_laid(t->m, t->ids, true, false, shifted) &&
                      t->m->gap == 16 &&
                      key_laid(t->m, t->ids, true, true, gapless);
    const bool same = laid && memcmp(plain, shifted, row) == 0 &&
                      memcmp(plain, gapless, row) != 0;
    free(plain);
    free(shifted);
    free(gapless);
    llm_reset(t->m);
    return same;
}

static uint8_t * blobs_copy(struct llm * m) {
    uint8_t * copy = malloc((size_t)state_bytes(m, m->position, 0));
    size_t at = 0;
    for (int32_t l = 0; copy != NULL && l < m->layers; l++) {
        void * blob[2];
        size_t size[2];
        layer_blobs(m, l, m->position, blob, size);
        for (int32_t k = 0; k < 2; k++) {
            memcpy(copy + at, blob[k], size[k]);
            at += size[k];
        }
    }
    return copy;
}

static bool blob_kept(const uint8_t * old, const uint8_t * now, size_t size,
                      size_t row, bool scan) {
    return scan ? memcmp(old, now, size) == 0 :
           memcmp(old, now, 8 * row) == 0 &&
           memcmp(old + 24 * row, now + 8 * row, 16 * row) == 0;
}

static bool blobs_kept(struct llm * m, const uint8_t * old) {
    const size_t row = (size_t)m->kv * sizeof(_Float16);
    size_t at = 0;
    int32_t kept = 0;
    for (int32_t l = 0; l < m->layers; l++) {
        void * blob[2];
        size_t size[2];
        layer_blobs(m, l, m->position, blob, size);
        const bool scan = recurrent(m, l);
        for (int32_t k = 0; k < 2; k++) {
            kept += blob_kept(old + at, blob[k], size[k], row, scan) ? 1 : 0;
            at += scan ? size[k] : size[k] + 16 * row;
        }
    }
    return kept == 2 * m->layers;
}

static bool cut_leaves_the_state_and_moves_every_kept_row(struct model * t) {
    const bool laid = encoded(t, story) > 40 &&
                      logits_of(t->m, t->ids, 40, 40, t->logits);
    uint8_t * old = laid ? blobs_copy(t->m) : NULL;
    if (old != NULL) {
        rows_cut(t->m, 8, 24);
    }
    const bool kept = old != NULL && t->m->position == 24 &&
                      blobs_kept(t->m, old);
    free(old);
    llm_reset(t->m);
    return kept;
}

static bool cut_moves_the_kept_rows_and_marks(struct model * t) {
    const size_t row = (size_t)t->m->kv * sizeof(_Float16);
    const struct layer * y = &t->m->layer[first_attention(t->m)];
    _Float16 * kept = malloc(16 * row);
    const bool laid = kept != NULL && encoded(t, story) > 40 &&
                      logits_of(t->m, t->ids, 40, 40, t->logits);
    if (laid) {
        memcpy(kept, y->values + (size_t)24 * t->m->kv, 16 * row);
        t->m->marked = 3;
        t->m->marks[0] = 8;
        t->m->marks[1] = 24;
        t->m->marks[2] = 32;
        rows_cut(t->m, 8, 24);
        marks_drop(t->m, 1, 16);
    }
    const bool moved = laid && t->m->position == 24 && t->m->gap == 16 &&
                       memcmp(kept, y->values + (size_t)8 * t->m->kv,
                              16 * row) == 0 &&
                       t->m->marked == 2 && t->m->marks[0] == 8 &&
                       t->m->marks[1] == 16;
    free(kept);
    llm_reset(t->m);
    return moved;
}

static bool room_kept(struct llm * m, int32_t marked, int32_t need) {
    const int32_t position = m->position;
    m->marked = marked;
    m->marks[0] = 8;
    m->marks[1] = 24;
    room_make(m, need);
    return m->position == position && m->gap == 0;
}

static bool nothing_is_cut_without_an_old_exchange(struct model * t) {
    struct llm * m = llm_open(t->path, SMALLEST, 2);
    const int32_t count = m != NULL ? encoded(t, story) : 0;
    const bool laid = count > 40 && llm_feed(m, t->ids, 40, NULL);
    const bool kept = laid && room_kept(m, 0, 40) && room_kept(m, 1, 40) &&
                      room_kept(m, 2, 8);
    llm_close(m);
    return kept;
}

static bool feed_refuses_a_position_past_the_context(struct model * t) {
    struct llm * m = llm_open(t->path, SMALLEST, 2);
    const int32_t count = m != NULL ? encoded(t, story) : 0;
    const bool laid = count > 8 && llm_feed(m, t->ids, 8, NULL);
    if (laid) {
        m->gap = m->context - 9;
    }
    const bool refused = laid && llm_feed(m, t->ids, 1, NULL) &&
                         !llm_feed(m, t->ids, 1, NULL) &&
                         llm_position(m) == 9;
    llm_close(m);
    return refused;
}

enum { SHIFT_TURNS = 12, SHIFT_CONTEXT = 256 };

static int32_t capitals_said(struct llm * m, struct collect * said) {
    static const char * const questions[SHIFT_TURNS] = {
        "What is the capital of France?", "What is the capital of Germany?",
        "What is the capital of Italy?", "What is the capital of Spain?",
        "What is the capital of Japan?", "What is the capital of Egypt?",
        "What is the capital of Canada?", "What is the capital of Peru?",
        "What is the capital of Kenya?", "What is the capital of Norway?",
        "What is the capital of Chile?", "What is the capital of Greece?"
    };
    const char * roles[2 * SHIFT_TURNS + 1] = { "system" };
    const char * contents[2 * SHIFT_TURNS + 1] = {
        "Answer in one short sentence." };
    int32_t count = 1;
    int32_t made = 0;
    for (int32_t i = 0; m != NULL && i < SHIFT_TURNS; i++) {
        const struct llm_reply r = greedy_reply(&said[i], 24);
        roles[count] = "user";
        contents[count] = questions[i];
        made += llm_chat(m, roles, contents, count + 1, &r) > 0 ? 1 : 0;
        roles[count + 1] = "assistant";
        contents[count + 1] = said[i].text.data != NULL ?
                              said[i].text.data : "";
        count += 2;
    }
    return made;
}

static bool gap_reloads(struct model * t, struct llm * m) {
    const bool saved = llm_state_save(m, "tmp/tests-shift.bin", "shift");
    struct llm * fresh = saved ? llm_open(t->path, SHIFT_CONTEXT, 0) : NULL;
    const bool loaded = fresh != NULL &&
                        llm_state_load(fresh, "tmp/tests-shift.bin",
                                       "shift") &&
                        fresh->gap == m->gap &&
                        fresh->position == m->position &&
                        fresh->marked == 0;
    llm_close(fresh);
    return loaded;
}

static bool chat_outgrows_the_context(struct model * t) {
    struct llm * m = llm_open(t->path, SHIFT_CONTEXT, 0);
    struct collect said[SHIFT_TURNS];
    memset(said, 0, sizeof said);
    const char * last = capitals_said(m, said) == SHIFT_TURNS ?
                        said[SHIFT_TURNS - 1].text.data : NULL;
    const bool grew = last != NULL && m->gap > 0 &&
                      m->position <= SHIFT_CONTEXT &&
                      strstr(last, "Athens") != NULL;
    const bool loaded = grew && gap_reloads(t, m);
    for (int32_t i = 0; i < SHIFT_TURNS; i++) {
        free(said[i].text.data);
    }
    llm_close(m);
    return loaded;
}

static void words_into(char * text, size_t size, const char * word,
                       int32_t count) {
    size_t at = 0;
    for (int32_t i = 0; i < count && at + strlen(word) + 1 < size; i++) {
        at += (size_t)snprintf(text + at, size - at, "%s ", word);
    }
    text[at] = 0;
}

static bool long_message_cuts_every_old_exchange(struct model * t) {
    enum { SMALL_CONTEXT = 256 };
    struct llm * m = llm_open(t->path, SMALL_CONTEXT, 0);
    char old[512];
    char last[1024];
    struct collect said[3] = { { 0 }, { 0 }, { 0 } };
    const struct llm_reply first = greedy_reply(&said[0], 4);
    const struct llm_reply second = greedy_reply(&said[1], 4);
    const struct llm_reply third = greedy_reply(&said[2], 4);
    const char * roles[] = { "user", "assistant", "user", "assistant",
                             "user" };
    const char * contents[] = { old, "", old, "", last };
    words_into(old, sizeof old, "apple", 60);
    words_into(last, sizeof last, "pear", 170);
    const bool told = m != NULL &&
                      llm_chat(m, roles, contents, 1, &first) > 0;
    contents[1] = said[0].text.data != NULL ? said[0].text.data : "";
    const bool again = told && llm_chat(m, roles, contents, 3, &second) > 0;
    contents[3] = said[1].text.data != NULL ? said[1].text.data : "";
    const int32_t gap = again ? m->gap : -1;
    const bool cut = again && llm_chat(m, roles, contents, 5, &third) > 0 &&
                     gap == 0 && m->gap > 0;
    free(said[0].text.data);
    free(said[1].text.data);
    free(said[2].text.data);
    llm_close(m);
    return cut;
}

struct placed {
    struct collect said;
    struct llm * m;
    int32_t first;
};

static bool placed_sink(void * context, const char * text, int32_t length) {
    struct placed * p = context;
    p->first = p->said.calls == 0 ? llm_position(p->m) : p->first;
    return collect_sink(&p->said, text, length);
}

static bool reply_runs_past_the_context_and_closes_its_turn(struct model * t) {
    enum { SMALL_CONTEXT = 128, LONG = 120 };
    struct llm * m = llm_open(t->path, SMALL_CONTEXT, 0);
    struct collect first = { 0 };
    struct placed second = { .m = m };
    const struct llm_reply short_reply = greedy_reply(&first, 8);
    struct llm_reply long_reply = greedy_reply(NULL, LONG);
    const char * roles[] = { "user", "assistant", "user" };
    const char * contents[] = { "Say hello.", "",
                                ("Write a long story about a lighthouse "
                                 "keeper.") };
    long_reply.sink = placed_sink;
    long_reply.context = &second;
    const bool said = m != NULL &&
                      llm_chat(m, roles, contents, 1, &short_reply) > 0;
    contents[1] = first.text.data != NULL ? first.text.data : "";
    const int32_t made = said ? llm_chat(m, roles, contents, 3, &long_reply) :
                         0;
    const bool ran = made + second.first > SMALL_CONTEXT + 1 &&
                     m->position <= SMALL_CONTEXT && m->fed.length > 0;
    free(first.text.data);
    free(second.said.text.data);
    llm_close(m);
    return ran;
}

static bool older_state_is_refused(struct model * t) {
    const char * path = "tmp/tests-state.bin";
    const bool saved = state_save(t, path);
    FILE * file = saved ? fopen(path, "r+b") : NULL;
    const bool written = file != NULL && fwrite("bonsai1", 1, 8, file) == 8;
    if (file != NULL) {
        fclose(file);
    }
    const int32_t position = llm_position(t->m);
    return written && !llm_state_load(t->m, path, "rules") &&
           llm_position(t->m) == position;
}

static const struct unit units[] = {
    { "trit positions cover the block once",
      trit_positions_cover_the_block_once },
    { "trit table decodes base three digits",
      trit_table_decodes_base_three_digits },
    { "decode row matches reference", decode_row_matches_reference },
    { "prefill tiles match reference", prefill_tiles_match_reference },
#ifdef BLAS
    { "prefill slabs match reference", prefill_slabs_match_reference },
#endif
    { "rotation round trips", rotation_round_trips },
    { "pool runs each item once", pool_runs_each_item_once },
    { "sample greedy takes argmax", sample_greedy_takes_argmax },
    { "sample top k keeps k tokens", sample_top_k_keeps_k_tokens },
    { "sample top p cuts the tail", sample_top_p_cuts_the_tail },
    { "penalties follow their formulas", penalties_follow_their_formulas },
    { "mark pick takes the first mark that frees enough",
      mark_pick_takes_the_first_mark_that_frees_enough },
    { "utf8 whole holds back cut characters",
      utf8_whole_holds_back_cut_characters },
    { "bytes grow and stay terminated", bytes_grow_and_stay_terminated },
    { "json reads members numbers and flags",
      json_reads_members_numbers_and_flags },
    { "json unescapes text", json_unescapes_text },
    { "json escapes text", json_escapes_text },
    { "messages read roles and contents", messages_read_roles_and_contents },
    { "request read parses and refuses", request_read_parses_and_refuses },
    { "routes answer models and not found",
      routes_answer_models_and_not_found },
    { "gguf valid refuses cut and lying files",
      gguf_valid_refuses_cut_and_lying_files },
    { "gguf valid refuses deep arrays", gguf_valid_refuses_deep_arrays },
    { "small integers keep their sign", small_integers_keep_their_sign },
    { "scalars past int32 are refused", scalars_past_int32_are_refused },
    { "arrays of another type are refused",
      arrays_of_another_type_are_refused },
    { "table open refuses too many keys", table_open_refuses_too_many_keys },
    { "config refuses shapes that do not fit",
      config_refuses_shapes_that_do_not_fit },
    { "feed refuses a count past int32", feed_refuses_a_count_past_int32 },
    { "sample without a pick gives a token",
      sample_without_a_pick_gives_a_token },
    { "json numbers without a value fall back",
      json_numbers_without_a_value_fall_back },
    { "open refuses missing and bad files",
      open_refuses_missing_and_bad_files }
};

static const struct check checks[] = {
    { "encode round trips text", encode_round_trips_text },
    { "specials encode as one token", specials_encode_as_one_token },
    { "encode counts past capacity", encode_counts_past_capacity },
    { "feed refuses bad ids and overflow",
      feed_refuses_bad_ids_and_overflow },
    { "batch and step agree", batch_and_step_agree },
#ifdef BLAS
    { "slabs and tiles agree", slabs_and_tiles_agree },
#endif
    { "one thread and many agree", one_thread_and_many_agree },
    { "reset repeats greedy text", reset_repeats_greedy_text },
    { "chat answers simple questions", chat_answers_simple_questions },
    { "chat reuses the prefix of a follow up",
      chat_reuses_the_prefix_of_a_follow_up },
    { "sink refusal stops and closes the turn",
      sink_refusal_stops_and_closes_the_turn },
    { "refused chat keeps the old chat", refused_chat_keeps_the_old_chat },
    { "zero character in a message is refused",
      zero_character_in_a_message_is_refused },
    { "chat inside a reply is refused", chat_inside_a_reply_is_refused },
    { "think budget closes and answers", think_budget_closes_and_answers },
    { "thought stays read in a follow up",
      thought_stays_read_in_a_follow_up },
    { "state load resumes the same text", state_load_resumes_the_same_text },
    { "state load refuses and keeps the model",
      state_load_refuses_and_keeps_the_model },
    { "cut keeps the position of a new row",
      cut_keeps_the_position_of_a_new_row },
    { "cut moves the kept rows and marks",
      cut_moves_the_kept_rows_and_marks },
    { "cut leaves the state and moves every kept row",
      cut_leaves_the_state_and_moves_every_kept_row },
    { "nothing is cut without an old exchange",
      nothing_is_cut_without_an_old_exchange },
    { "feed refuses a position past the context",
      feed_refuses_a_position_past_the_context },
    { "chat outgrows the context", chat_outgrows_the_context },
    { "long message cuts every old exchange",
      long_message_cuts_every_old_exchange },
    { "reply runs past the context and closes its turn",
      reply_runs_past_the_context_and_closes_its_turn },
    { "older state is refused", older_state_is_refused }
};

static int32_t report(const char * name, bool passed, double started) {
    printf("%s %-42s %6.2f s\n", passed ? "pass" : "FAIL", name,
           now() - started);
    fflush(stdout);
    return passed ? 0 : 1;
}

static int32_t units_run(void) {
    struct kernel k = { 0 };
    int32_t failed = 0;
    kernel_open(&k);
    for (size_t i = 0; i < sizeof units / sizeof units[0]; i++) {
        const double started = now();
        failed += report(units[i].name, units[i].run(&k), started);
    }
    kernel_close(&k);
    return failed;
}

static int32_t checks_run(struct model * t) {
    int32_t failed = 0;
    for (size_t i = 0; i < sizeof checks / sizeof checks[0]; i++) {
        const double started = now();
        failed += report(checks[i].name, checks[i].run(t), started);
    }
    return failed;
}

static int32_t model_run(const char * path) {
    struct model t = { .m = llm_open(path, 4096, 0), .path = path };
    int32_t failed = 0;
    if (t.m != NULL) {
        t.logits = malloc((size_t)llm_vocab(t.m) * sizeof(float));
        t.other = malloc((size_t)llm_vocab(t.m) * sizeof(float));
        t.ids = malloc((size_t)llm_capacity(t.m) * sizeof(int32_t));
        failed = checks_run(&t);
    } else {
        printf("skip %d model checks: cannot open %s\n",
               (int)(sizeof checks / sizeof checks[0]), path);
    }
    free(t.logits);
    free(t.other);
    free(t.ids);
    llm_close(t.m);
    return failed;
}

enum { TALK_TEXT = 4096, TALK_TURNS = 100, TALK_LIMIT = 200,
       TALK_SPARE = 16, TALK_CONTEXT = 32768 };

#define THUMB "\xF0\x9F\x91\x8D"
#define ARRAY(a) ((int32_t)(sizeof (a) / sizeof (a)[0]))

struct list {
    const char ** item;
    int32_t count;
};

struct talk {
    struct llm * m;
    int32_t * ids;
    float * logits;
    char (* text)[TALK_TEXT];
    int32_t * tokens;
    int32_t window;
    int32_t base;
    int32_t first;
    int32_t count;
    int32_t shifts;
};

struct fact {
    int32_t name;
    int32_t thing;
    int32_t told;
    int32_t last;
};

static uint64_t talk_random(uint64_t * state) {
    *state += 0x9E3779B97F4A7C15ull;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static int32_t below(uint64_t * state, int32_t n) {
    return (int32_t)(talk_random(state) % (uint64_t)(n > 0 ? n : 1));
}

static bool one_token(struct talk * t, const char * word) {
    char form[TALK_SPARE * 8];
    int32_t ones = 0;
    for (int32_t i = 0; i < 4; i++) {
        snprintf(form, sizeof form, "%s%s", i < 2 ? "" : " ", word);
        char * head = form + (i < 2 ? 0 : 1);
        *head = (char)(i % 2 == 0 ? *head : toupper((unsigned char)*head));
        ones += llm_encode(t->m, form, t->ids, TALK_SPARE) == 1 ? 1 : 0;
    }
    return ones == 4;
}

static bool listed(const char * const * all, int32_t count,
                   const char * word) {
    int32_t i = 0;
    while (i < count && strcasecmp(all[i], word) != 0) {
        i++;
    }
    return i < count;
}

static struct list words_kept(struct talk * t, const char * const * all,
                              int32_t count, bool things) {
    struct list kept = { .item = calloc((size_t)count, sizeof(char *)) };
    for (int32_t i = 0; kept.item != NULL && i < count; i++) {
        if (one_token(t, all[i]) &&
            (things || !listed(words_things, ARRAY(words_things), all[i]))) {
            kept.item[kept.count] = all[i];
            kept.count++;
        }
    }
    return kept;
}

static int32_t talk_fed(struct talk * t, const char * text) {
    const int32_t n = llm_encode(t->m, text, t->ids, llm_capacity(t->m));
    return n <= llm_capacity(t->m) && llm_feed(t->m, t->ids, n, t->logits) ?
           n : 0;
}

static int32_t talk_used(const struct talk * t) {
    int32_t sum = t->base;
    for (int32_t i = t->first; i < t->count; i++) {
        sum += t->tokens[i];
    }
    return sum;
}

static bool oldest_dropped(struct talk * t, int32_t need) {
    const int32_t room = need + t->window / 4;
    const int32_t goal = t->window - t->window / 4;
    const int32_t before = t->first;
    const bool full = talk_used(t) + room > t->window;
    while (full && t->first < t->count && talk_used(t) + room > goal) {
        t->first++;
    }
    t->shifts += t->first > before ? 1 : 0;
    return t->first > before;
}

static void talk_room(struct talk * t, const char * head, int32_t need) {
    if (oldest_dropped(t, need)) {
        llm_reset(t->m);
        talk_fed(t, head);
        for (int32_t i = t->first; i < t->count; i++) {
            talk_fed(t, t->text[i]);
        }
    }
}

static void talk_lay(struct talk * t, const char * head, const char * text) {
    snprintf(t->text[t->count], TALK_TEXT, "%s", text);
    t->tokens[t->count] = llm_encode(t->m, text, t->ids, llm_capacity(t->m));
    talk_room(t, head, t->tokens[t->count]);
    t->count++;
    talk_fed(t, text);
}

static int32_t fact_asked(uint64_t * random, const struct fact * facts,
                          int32_t known, int32_t turn) {
    const int32_t want = below(random, turn);
    const int32_t start = below(random, known);
    int32_t best = start;
    for (int32_t i = 1; i < known; i++) {
        const int32_t k = (start + i) % known;
        best = abs(turn - facts[k].last - want) <
               abs(turn - facts[best].last - want) ? k : best;
    }
    return best;
}

static void fact_say(char * text, const struct list * names,
                     const struct list * things, const struct fact * f,
                     uint64_t * random) {
    const char * thing = things->item[f->thing];
    int32_t at = snprintf(text, TALK_TEXT, "<|im_start|>user\n%s has %s %s.",
                          names->item[f->name],
                          strchr("aeiou", thing[0]) != NULL ? "an" : "a",
                          thing);
    for (int32_t i = 0; i < 8; i++) {
        at += snprintf(text + at, (size_t)(TALK_TEXT - at), " %s",
                       words_filler[below(random, ARRAY(words_filler))]);
    }
    snprintf(text + at, (size_t)(TALK_TEXT - at), " Reply " THUMB
             ".<|im_end|>\n<|im_start|>assistant\n" THUMB "<|im_end|>\n");
}

static int32_t option_of(struct talk * t, const char * thing) {
    char form[TALK_SPARE * 8];
    int32_t id = 0;
    snprintf(form, sizeof form, " %s", thing);
    llm_encode(t->m, form, &id, 1);
    return id;
}

static int32_t best_thing(struct talk * t, const struct list * things) {
    int32_t best = 0;
    for (int32_t i = 1; i < things->count; i++) {
        best = t->logits[option_of(t, things->item[i])] >
               t->logits[option_of(t, things->item[best])] ? i : best;
    }
    return best;
}

static bool fact_ask(struct talk * t, const char * head,
                     const struct list * names, const struct list * things,
                     const struct fact * f, int32_t turn) {
    const char * name = names->item[f->name];
    const char * thing = things->item[f->thing];
    char question[TALK_TEXT / 2];
    char answer[TALK_SPARE * 8];
    snprintf(question, sizeof question, "<|im_start|>user\nWhat does %s "
             "have? One word.<|im_end|>\n<|im_start|>assistant\n%s%s's "
             "thing is the", name, thinkless, name);
    snprintf(answer, sizeof answer, " %s<|im_end|>\n", thing);
    snprintf(t->text[t->count], TALK_TEXT, "%s%s", question, answer);
    t->tokens[t->count] = llm_encode(t->m, t->text[t->count], t->ids,
                                     llm_capacity(t->m));
    talk_room(t, head, t->tokens[t->count]);
    talk_fed(t, question);
    const int32_t got = best_thing(t, things);
    printf("recall %3d ctx %5d back %3d %s want %s got %s %s\n", turn,
           llm_position(t->m), turn - f->last, name, thing,
           things->item[got], f->told >= t->first ? "kept" : "dropped");
    talk_fed(t, answer);
    t->count++;
    return got == f->thing;
}

static void names_shuffle(struct list * names, uint64_t * random) {
    for (int32_t i = names->count - 1; i > 0; i--) {
        const int32_t j = below(random, i + 1);
        const char * name = names->item[i];
        names->item[i] = names->item[j];
        names->item[j] = name;
    }
}

static bool recall(struct talk * t, const struct list * names,
                   const struct list * things, int32_t turns) {
    static const char head[] = "<|im_start|>system\nI will tell you what "
        "people have. Reply " THUMB " to facts. When I ask what someone "
        "has, reply with one word: the thing.<|im_end|>\n";
    struct fact facts[TALK_TURNS] = { 0 };
    int32_t right[2] = { 0, 0 };
    int32_t asked[2] = { 0, 0 };
    char text[TALK_TEXT];
    uint64_t random = 1;
    t->base = talk_fed(t, head);
    for (int32_t turn = 1; t->base > 0 && turn <= turns; turn++) {
        struct fact * said = &facts[turn - 1];
        *said = (struct fact){ .name = turn - 1, .last = turn,
                               .thing = below(&random, things->count) };
        fact_say(text, names, things, said, &random);
        said->told = t->count;
        talk_lay(t, head, text);
        struct fact * f = &facts[fact_asked(&random, facts, turn, turn)];
        const bool got = fact_ask(t, head, names, things, f, turn);
        const bool kept = f->told >= t->first;
        right[kept] += got ? 1 : 0;
        asked[kept]++;
        f->told = t->count - 1;
        f->last = turn;
    }
    printf("recall window %d: kept %d/%d, dropped %d/%d, shifts %d\n",
           t->window, right[1], asked[1], right[0], asked[0], t->shifts);
    return asked[1] > 0 && right[1] * 10 >= asked[1] * 7 &&
           right[0] * 10 <= asked[0] * 2;
}

static bool capital_named(const char * text, const char * capital) {
    const char * form = capital;
    bool found = false;
    while (!found && *form != 0) {
        const size_t length = strcspn(form, "|");
        size_t at = 0;
        while (text[at] != 0 &&
               (strncasecmp(text + at, form, length) != 0 ||
                (at > 0 && isalnum((unsigned char)text[at - 1])))) {
            at++;
        }
        found = text[at] != 0;
        form += length + (form[length] == '|' ? 1 : 0);
    }
    return found;
}

static bool capital_ask(struct talk * t, const char * country,
                        const char * capital) {
    const char * roles[2 * ARRAY(words_capitals) + 2] = { "system" };
    const char * contents[2 * ARRAY(words_capitals) + 2] = {
        "You are a helpful assistant. Today is 2026-12-25." };
    struct collect said = { 0 };
    const struct llm_reply r = greedy_reply(&said, TALK_LIMIT);
    int32_t count = 1;
    snprintf(t->text[TALK_TURNS + t->count], TALK_TEXT, "What is the "
             "capital of %s? Answer in two short sentences.", country);
    oldest_dropped(t, llm_encode(t->m, t->text[TALK_TURNS + t->count],
                                 t->ids, TALK_SPARE) + TALK_SPARE);
    for (int32_t i = t->first; i <= t->count; i++) {
        roles[count] = "user";
        contents[count] = t->text[TALK_TURNS + i];
        roles[count + 1] = "assistant";
        contents[count + 1] = t->text[i];
        count += 2;
    }
    const int32_t before = talk_used(t);
    const int32_t made = llm_chat(t->m, roles, contents, count - 1, &r);
    const bool right = made > 0 && said.text.data != NULL &&
                       capital_named(said.text.data, capital);
    snprintf(t->text[t->count], TALK_TEXT, "%s",
             said.text.data != NULL ? said.text.data : "");
    t->tokens[t->count] = llm_position(t->m) - before;
    printf("capital %2d ctx %5d gap %5d %s %s\n", t->count + 1,
           llm_position(t->m), t->m->gap, right ? "right" : "WRONG", country);
    t->count++;
    free(said.text.data);
    return right;
}

static bool capitals(struct talk * t) {
    int32_t right = 0;
    for (int32_t i = 0; i < ARRAY(words_capitals); i++) {
        right += capital_ask(t, words_capitals[i][0], words_capitals[i][1]) ?
                 1 : 0;
    }
    printf("capitals window %d context %d: %d/%d right, shifts %d, gap %d\n",
           t->window, llm_capacity(t->m), right, ARRAY(words_capitals),
           t->shifts, t->m->gap);
    return right * 9 >= ARRAY(words_capitals) * 8;
}

static int32_t talk_run(const char * path, int32_t context, int32_t window,
                        bool chat, int32_t turns) {
    struct talk t = { .m = llm_open(path, context, 0), .window = window };
    t.ids = malloc(TALK_CONTEXT * sizeof(int32_t));
    t.text = calloc(2 * TALK_TURNS, TALK_TEXT);
    t.tokens = calloc(2 * TALK_TURNS, sizeof(int32_t));
    t.logits = t.m != NULL ? malloc((size_t)llm_vocab(t.m) * sizeof(float)) :
               NULL;
    struct list names = { 0 };
    struct list things = { 0 };
    const bool ready = t.logits != NULL && t.ids != NULL && t.text != NULL &&
                       t.tokens != NULL;
    if (ready && !chat) {
        names = words_kept(&t, words_names, ARRAY(words_names), false);
        things = words_kept(&t, words_things, ARRAY(words_things), true);
        uint64_t random = 7;
        names_shuffle(&names, &random);
        printf("recall: %d names and %d things of one token\n", names.count,
               things.count);
    }
    const int32_t asked = turns < names.count ? turns : names.count;
    const bool scored = ready && (chat ? capitals(&t) :
                        things.count > 1 && recall(&t, &names, &things,
                                                   asked));
    const int32_t reached = scored ? talk_used(&t) : 0;
    free(names.item);
    free(things.item);
    free(t.logits);
    free(t.ids);
    free(t.text);
    free(t.tokens);
    llm_close(t.m);
    return reached;
}

static int32_t window_of(int32_t reached) {
    const int32_t third = reached / 3 / 128 * 128;
    return third > 512 ? third : 512;
}

static int32_t talks_run(const char * path) {
    const int32_t told = talk_run(path, TALK_CONTEXT, TALK_CONTEXT, false,
                                  TALK_TURNS);
    const int32_t asked = told > 0 ?
        talk_run(path, TALK_CONTEXT, window_of(told), false, TALK_TURNS) : 0;
    const int32_t chatted = talk_run(path, TALK_CONTEXT, TALK_CONTEXT, true,
                                     0);
    const int32_t exact = chatted > 0 ?
        talk_run(path, TALK_CONTEXT, window_of(chatted), true, 0) : 0;
    const int32_t soft = chatted > 0 ?
        talk_run(path, window_of(chatted), TALK_CONTEXT, true, 0) : 0;
    return told > 0 && asked > 0 && chatted > 0 && exact > 0 && soft > 0 ?
           0 : 1;
}

int main(int argc, const char * argv[]) {
    const char * path = argc > 1 ? argv[1] : "";
    const bool full = argc > 2 && strcmp(argv[2], "--full") == 0;
    const int32_t failed = units_run() + model_run(path) +
                           (full ? talks_run(path) : 0);
    printf("tests: %d failed\n", failed);
    return failed == 0 ? 0 : 1;
}
