#include "bonsai.h"
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && \
    defined(__AVX512BW__)
#include <immintrin.h>
#define VNNI 1
#endif
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#if defined(BLAS) && defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#elif defined(BLAS)
#include <cblas.h>
#endif

#ifndef BONSAI_FLAGS
#define BONSAI_FLAGS ""
#endif

enum { BLOCK = 128, BLOCK_BYTES = 28, PACKED = 26, VALUES = 256, F32 = 0,
       PTQ1_0 = 143, STRING = 8, ARRAY = 9, I32 = 5, WORD = 256, NAME = 96,
       WIDTHS = 8, CONTEXT = 65536, SPINS = 100000, READ = 512,
       WRITE = 128, CHUNK = 128, TILE = 4, PIECE = 256, SMALL = 65536,
       SLAB = 512, DIGITS = 5, LANES = 32, NEST = 8, MARKS = 512 };

static const int32_t scalar_bytes[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8,
                                          8, 8 };

struct span {
    int32_t at;
    int32_t size;
};

struct ids {
    int32_t * out;
    int32_t capacity;
    int32_t count;
};

struct table {
    const uint8_t ** key;
    int32_t * size;
    int32_t * value;
    uint32_t slots;
};

struct pick {
    float p;
    int32_t id;
};

struct bytes {
    char * data;
    size_t length;
    size_t capacity;
};

struct quant {
    int8_t x[DIGITS * LANES];
    float scale;
    int32_t sum;
};

struct layer {
    const float * attn_norm;
    const float * post_norm;
    const uint8_t * up;
    const uint8_t * gate;
    const uint8_t * down;
    const uint8_t * qkv;
    const uint8_t * z;
    const uint8_t * out;
    const float * beta;
    const float * alpha;
    const float * conv_w;
    const float * dt;
    const float * a;
    const float * scan_norm;
    const uint8_t * q;
    const uint8_t * k;
    const uint8_t * v;
    const float * q_norm;
    const float * k_norm;
    float * conv;
    float * state;
    _Float16 * keys;
    _Float16 * values;
};

struct work {
    float * x;
    float * normed;
    float * contrib;
    float * rotated;
    float * mixed;
    float * conv_out;
    float * z;
    float * o;
    float * beta;
    float * alpha;
    float * sk;
    float * d;
    float * gate;
    float * up;
    float * qfull;
    float * q;
    float * mix;
    float * ks;
    float * vs;
    float * scores;
};

struct llm;

typedef void (* task)(struct llm * m, const void * job, int32_t begin,
                      int32_t end);

struct pool {
    pthread_t * threads;
    int32_t count;
    pthread_mutex_t lock;
    pthread_cond_t wake;
    task run;
    const void * job;
    int32_t items;
    int32_t chunk;
    atomic_int next;
    atomic_int busy;
    _Atomic uint64_t generation;
    atomic_bool stop;
};

struct llm {
    const uint8_t * file;
    size_t size;
    const uint8_t * cursor;
    const uint8_t * infos;
    const uint8_t * data;
    uint64_t tensor_count;
    int32_t alignment;
    int32_t layers;
    int32_t dim;
    int32_t ffn;
    int32_t heads;
    int32_t groups;
    int32_t head;
    int32_t rot;
    int32_t dstate;
    int32_t scans;
    int32_t vheads;
    int32_t kernel;
    int32_t interval;
    int32_t context;
    int32_t had;
    int32_t grouped;
    float rope_base;
    float eps;
    int32_t key;
    int32_t value;
    int32_t conv;
    int32_t wide;
    int32_t kv;
    int32_t vocab;
    int32_t capacity;
    int32_t position;
    int32_t gap;
    int32_t drafts;
    int32_t marked;
    int32_t marks[MARKS];
    int32_t widths[WIDTHS];
    int32_t width_count;
    float * signs;
    int32_t sign_count;
    const uint8_t ** token_text;
    int32_t * token_size;
    int32_t * token_type;
    int32_t type_count;
    struct table vocabulary;
    struct table merges;
    struct layer * layer;
    const uint8_t * embed;
    const uint8_t * unembed;
    const float * output_norm;
    float trit[5][VALUES];
    struct quant * quant;
    float * slab;
    float * block;
    struct pick * picks;
    struct work work;
    struct pool pool;
    struct bytes fed;
    bool replying;
    int32_t * ids;
    float * logits;
    uint64_t random;
    int32_t faults;
};

static uint32_t le32(const uint8_t * p) {
    uint32_t value;
    memcpy(&value, p, sizeof value);
    return value;
}

static uint64_t le64(const uint8_t * p) {
    uint64_t value;
    memcpy(&value, p, sizeof value);
    return value;
}

static double number(const uint8_t * p, uint32_t type) {
    uint64_t bits = 0;
    float f = 0.0f;
    double d = 0.0;
    memcpy(&bits, p, type < 13 ? (size_t)scalar_bytes[type] : 0);
    memcpy(&f, &bits, sizeof f);
    memcpy(&d, &bits, sizeof d);
    return type == 6 ? (double)f : type == 12 ? d :
           type == 1 ? (double)(int8_t)bits :
           type == 3 ? (double)(int16_t)bits :
           type == 5 ? (double)(int32_t)bits :
           type == 11 ? (double)(int64_t)bits : (double)bits;
}

static bool key_is(const uint8_t * key, uint64_t size, const char * name) {
    return size == strlen(name) && memcmp(key, name, (size_t)size) == 0;
}

static void say(const char * format, ...) {
    va_list args;
    va_start(args, format);
    vfprintf(stderr, format, args);
    va_end(args);
    fputc('\n', stderr);
}

static uint32_t hash(const uint8_t * key, int32_t size) {
    uint32_t h = 2166136261u;
    for (int32_t i = 0; i < size; i++) {
        h = (h ^ key[i]) * 16777619u;
    }
    return h;
}

static int32_t table_slot(const struct table * t, const uint8_t * key,
                          int32_t size) {
    uint32_t slot = hash(key, size) % t->slots;
    while (t->key[slot] != NULL && (t->size[slot] != size ||
           memcmp(t->key[slot], key, (size_t)size) != 0)) {
        slot = (slot + 1) % t->slots;
    }
    return (int32_t)slot;
}

static int32_t table_find(const struct table * t, const uint8_t * key,
                          int32_t size) {
    const int32_t slot = table_slot(t, key, size);
    return t->key[slot] != NULL ? t->value[slot] : -1;
}

static void table_put(struct table * t, const uint8_t * key, int32_t size,
                      int32_t value) {
    const int32_t slot = table_slot(t, key, size);
    if (t->key[slot] == NULL) {
        t->key[slot] = key;
        t->size[slot] = size;
        t->value[slot] = value;
    }
}

static bool table_open(struct table * t, uint64_t count) {
    const bool fits = count <= UINT32_MAX / 4;
    uint32_t slots = 1024;
    while (fits && slots < 2 * count + 2) {
        slots *= 2;
    }
    t->key = fits ? calloc(slots, sizeof(uint8_t *)) : NULL;
    t->size = fits ? calloc(slots, sizeof(int32_t)) : NULL;
    t->value = fits ? calloc(slots, sizeof(int32_t)) : NULL;
    t->slots = slots;
    return t->key != NULL && t->size != NULL && t->value != NULL;
}

static void table_close(struct table * t) {
    free(t->key);
    free(t->size);
    free(t->value);
}

static const uint8_t * span_end(const uint8_t * p, const uint8_t * end,
                                uint64_t bytes) {
    return p != NULL && p <= end && bytes <= (uint64_t)(end - p) ?
           p + bytes : NULL;
}

static const uint8_t * value_end(const uint8_t * p, const uint8_t * end,
                                 uint32_t type, int32_t depth);

static const uint8_t * array_end(const uint8_t * p, const uint8_t * end,
                                 int32_t depth) {
    const uint8_t * at = span_end(p, end, 12);
    const uint32_t type = at != NULL ? le32(p) : 0;
    const uint64_t count = at != NULL ? le64(p + 4) : 0;
    const uint64_t size = type < 13 ? (uint64_t)scalar_bytes[type] : 0;
    if (at != NULL && size > 0) {
        at = count <= (uint64_t)(end - at) / size ? at + count * size : NULL;
    }
    for (uint64_t i = 0; at != NULL && size == 0 && i < count; i++) {
        at = value_end(at, end, type, depth);
    }
    return at;
}

static const uint8_t * value_end(const uint8_t * p, const uint8_t * end,
                                 uint32_t type, int32_t depth) {
    const uint8_t * body = type == STRING ? span_end(p, end, 8) : NULL;
    const uint8_t * at = NULL;
    if (type == STRING) {
        at = body != NULL ? span_end(body, end, le64(p)) : NULL;
    } else if (type == ARRAY) {
        at = depth < NEST ? array_end(p, end, depth + 1) : NULL;
    } else if (type < 13 && scalar_bytes[type] > 0) {
        at = span_end(p, end, (uint64_t)scalar_bytes[type]);
    }
    return at;
}

static bool gguf_valid(const struct llm * m) {
    const uint8_t * end = m->file + m->size;
    const uint64_t pairs = le64(m->file + 16);
    const uint64_t tensors = le64(m->file + 8);
    const uint8_t * at = m->file + 24;
    for (uint64_t i = 0; at != NULL && i < pairs; i++) {
        const uint8_t * key = value_end(at, end, STRING, 0);
        const uint8_t * typed = span_end(key, end, 4);
        at = typed != NULL ? value_end(typed, end, le32(key), 0) : NULL;
    }
    for (uint64_t i = 0; at != NULL && i < tensors; i++) {
        const uint8_t * name = value_end(at, end, STRING, 0);
        const uint8_t * shape = span_end(name, end, 4);
        const uint32_t dims = shape != NULL ? le32(name) : 0;
        at = shape != NULL && dims <= 4 ?
             span_end(shape, end, (uint64_t)dims * 8 + 12) : NULL;
    }
    return at != NULL;
}

static void value_skip(struct llm * m, uint32_t type);

static void array_skip(struct llm * m) {
    const uint32_t type = le32(m->cursor);
    const uint64_t count = le64(m->cursor + 4);
    m->cursor += 12;
    for (uint64_t i = 0; i < count; i++) {
        value_skip(m, type);
    }
}

static void value_skip(struct llm * m, uint32_t type) {
    if (type == STRING) {
        m->cursor += 8 + le64(m->cursor);
    } else if (type == ARRAY) {
        array_skip(m);
    } else {
        m->cursor += type < 13 ? scalar_bytes[type] : 0;
    }
}

static void tokens_read(struct llm * m) {
    const uint64_t count = le64(m->cursor + 4);
    const uint8_t * p = m->cursor + 12;
    const bool opened = le32(m->cursor) == STRING &&
                        table_open(&m->vocabulary, count);
    m->vocab = opened ? (int32_t)count : 0;
    m->token_text = calloc((size_t)m->vocab + 1, sizeof(uint8_t *));
    m->token_size = calloc((size_t)m->vocab + 1, sizeof(int32_t));
    const bool made = opened && m->token_text != NULL &&
                      m->token_size != NULL;
    int32_t i = 0;
    while (made && i < m->vocab && le64(p) < INT32_MAX) {
        m->token_size[i] = (int32_t)le64(p);
        m->token_text[i] = p + 8;
        table_put(&m->vocabulary, m->token_text[i], m->token_size[i], i);
        p += 8 + m->token_size[i];
        i++;
    }
    m->faults += made && i == m->vocab ? 0 : 1;
}

static void merges_read(struct llm * m) {
    const uint64_t count = le64(m->cursor + 4);
    const uint8_t * p = m->cursor + 12;
    const bool made = le32(m->cursor) == STRING &&
                      table_open(&m->merges, count);
    uint64_t i = 0;
    while (made && i < count && le64(p) < INT32_MAX) {
        table_put(&m->merges, p + 8, (int32_t)le64(p), (int32_t)i);
        p += 8 + le64(p);
        i++;
    }
    m->faults += made && i == count ? 0 : 1;
}

static void types_read(struct llm * m) {
    const uint64_t count = le64(m->cursor + 4);
    const bool typed = le32(m->cursor) == I32 && count <= INT32_MAX;
    m->token_type = typed ? calloc((size_t)count + 1, sizeof(int32_t)) : NULL;
    m->type_count = m->token_type != NULL ? (int32_t)count : 0;
    for (int64_t i = 0; i < m->type_count; i++) {
        m->token_type[i] = (int32_t)le32(m->cursor + 12 + i * 4);
    }
    m->faults += m->token_type != NULL ? 0 : 1;
}

static void widths_read(struct llm * m) {
    const uint64_t count = le64(m->cursor + 4);
    const bool typed = le32(m->cursor) == I32 && count <= WIDTHS;
    m->width_count = typed ? (int32_t)count : 0;
    for (int32_t i = 0; i < m->width_count; i++) {
        m->widths[i] = (int32_t)le32(m->cursor + 12 + i * 4);
    }
    m->faults += typed ? 0 : 1;
}

static void signs_read(struct llm * m) {
    const uint64_t count = le64(m->cursor + 4);
    const bool typed = le32(m->cursor) == I32 && count <= INT32_MAX;
    m->signs = typed ? malloc((size_t)count * sizeof(float)) : NULL;
    m->sign_count = m->signs != NULL ? (int32_t)count : 0;
    for (int64_t i = 0; i < m->sign_count; i++) {
        m->signs[i] = (int32_t)le32(m->cursor + 12 + i * 4) < 0 ? -1.0f :
                      1.0f;
    }
    m->faults += m->signs != NULL ? 0 : 1;
}

static void array_read(struct llm * m, const uint8_t * key, uint64_t size) {
    if (key_is(key, size, "tokenizer.ggml.tokens")) {
        tokens_read(m);
    } else if (key_is(key, size, "tokenizer.ggml.merges")) {
        merges_read(m);
    } else if (key_is(key, size, "tokenizer.ggml.token_type")) {
        types_read(m);
    } else if (key_is(key, size, "prism.hadamard.sign_widths")) {
        widths_read(m);
    } else if (key_is(key, size, "prism.hadamard.sign_values")) {
        signs_read(m);
    }
}

static void scalar_read(struct llm * m, const uint8_t * key, uint64_t size,
                        uint32_t type) {
    const struct { const char * name; int32_t * slot; } ints[] = {
        { "qwen35.block_count", &m->layers },
        { "qwen35.embedding_length", &m->dim },
        { "qwen35.feed_forward_length", &m->ffn },
        { "qwen35.attention.head_count", &m->heads },
        { "qwen35.attention.head_count_kv", &m->groups },
        { "qwen35.attention.key_length", &m->head },
        { "qwen35.rope.dimension_count", &m->rot },
        { "qwen35.ssm.state_size", &m->dstate },
        { "qwen35.ssm.group_count", &m->scans },
        { "qwen35.ssm.time_step_rank", &m->vheads },
        { "qwen35.ssm.conv_kernel", &m->kernel },
        { "qwen35.full_attention_interval", &m->interval },
        { "qwen35.context_length", &m->context },
        { "qwen35.nextn_predict_layers", &m->drafts },
        { "prism.hadamard.block_size", &m->had },
        { "prism.hadamard.gdn_v_grouped", &m->grouped },
        { "general.alignment", &m->alignment }
    };
    const double value = number(m->cursor, type);
    const int32_t whole = value >= INT32_MIN && value <= INT32_MAX ?
                          (int32_t)value : -1;
    for (size_t i = 0; i < sizeof ints / sizeof ints[0]; i++) {
        if (key_is(key, size, ints[i].name)) {
            *ints[i].slot = whole;
        }
    }
    if (key_is(key, size, "qwen35.rope.freq_base")) {
        m->rope_base = (float)value;
    } else if (key_is(key, size, "qwen35.attention.layer_norm_rms_epsilon")) {
        m->eps = (float)value;
    }
}

static void metadata_read(struct llm * m, uint64_t count) {
    for (uint64_t i = 0; i < count; i++) {
        const uint64_t size = le64(m->cursor);
        const uint8_t * key = m->cursor + 8;
        const uint32_t type = le32(key + size);
        m->cursor = key + size + 4;
        if (type == ARRAY) {
            array_read(m, key, size);
        } else if (type != STRING) {
            scalar_read(m, key, size, type);
        }
        value_skip(m, type);
    }
}

static void tensors_skip(struct llm * m) {
    const uint64_t a = m->alignment > 0 ? (uint64_t)m->alignment : 32;
    m->tensor_count = le64(m->file + 8);
    m->infos = m->cursor;
    for (uint64_t i = 0; i < m->tensor_count; i++) {
        m->cursor += 8 + le64(m->cursor);
        m->cursor += 4 + le32(m->cursor) * 8 + 12;
    }
    m->data = m->file + ((uint64_t)(m->cursor - m->file) + a - 1) / a * a;
}

static uint64_t tensor_offset(const struct llm * m, const char * name,
                              uint32_t type, int64_t in, int64_t out) {
    const uint8_t * p = m->infos;
    uint64_t found = UINT64_MAX;
    for (uint64_t i = 0; i < m->tensor_count; i++) {
        const uint64_t size = le64(p);
        const uint8_t * key = p + 8;
        const uint32_t dims = le32(key + size);
        const uint8_t * shape = key + size + 4;
        const uint8_t * tail = shape + dims * 8;
        const bool shaped = le64(shape) == (uint64_t)in &&
                            (dims == 1 ? out == 0 : dims == 2 &&
                             le64(shape + 8) == (uint64_t)out);
        if (key_is(key, size, name) && le32(tail) == type && shaped) {
            found = le64(tail + 4);
        }
        p = tail + 12;
    }
    return found;
}

static const uint8_t * tensor(struct llm * m, const char * format,
                              int32_t layer, uint32_t type, int64_t in,
                              int64_t out) {
    char name[NAME];
    snprintf(name, sizeof name, format, layer);
    const uint64_t found = tensor_offset(m, name, type, in, out);
    const uint64_t start = (uint64_t)(m->data - m->file);
    const uint64_t count = (uint64_t)in * (uint64_t)(out > 0 ? out : 1);
    const uint64_t bytes = type == F32 ? count * 4 :
                           count / BLOCK * BLOCK_BYTES;
    const bool inside = found <= m->size && start <= m->size - found &&
                        bytes <= m->size - start - found;
    if (!inside) {
        say("bonsai: tensor %s missing or misshaped", name);
    }
    m->faults += inside ? 0 : 1;
    return inside ? m->data + found : NULL;
}

static const float * floats_at(struct llm * m, const char * format,
                               int32_t layer, int64_t in, int64_t out) {
    return (const float *)(const void *)tensor(m, format, layer, F32, in,
                                               out);
}

static const uint8_t * ternary(struct llm * m, const char * format,
                               int32_t layer, int64_t in, int64_t out) {
    return tensor(m, format, layer, PTQ1_0, in, out);
}

static const float * signs_for(const struct llm * m, int32_t width) {
    const float * found = NULL;
    int32_t at = 0;
    for (int32_t i = 0; i < m->width_count; i++) {
        found = m->widths[i] == width ? m->signs + at : found;
        at += m->widths[i];
    }
    return at <= m->sign_count ? found : NULL;
}

static bool recurrent(const struct llm * m, int32_t layer) {
    return (layer + 1) % m->interval != 0;
}

static int32_t larger(int32_t a, int32_t b) {
    return a > b ? a : b;
}

static int32_t shape(int64_t n) {
    return n > 0 && n <= INT32_MAX ? (int32_t)n : -1;
}

static void config_derive(struct llm * m, int32_t context) {
    const int32_t wanted = context > 0 ? context : CONTEXT;
    m->layers = m->drafts <= 0 ? m->layers :
                m->drafts < m->layers ? m->layers - m->drafts : 0;
    m->key = shape((int64_t)m->dstate * m->scans);
    m->value = shape((int64_t)m->dstate * m->vheads);
    m->conv = shape(2 * (int64_t)m->key + m->value);
    m->wide = shape((int64_t)m->heads * m->head);
    m->kv = shape((int64_t)m->groups * m->head);
    m->capacity = wanted < m->context ? wanted : m->context;
}

static bool signs_fit(const struct llm * m) {
    int64_t total = 0;
    int32_t i = 0;
    while (i < m->width_count && m->widths[i] >= 0) {
        total += m->widths[i];
        i++;
    }
    return i == m->width_count && total <= m->sign_count;
}

static bool shapes_fit(const struct llm * m) {
    const int32_t rows[] = { m->dim, m->ffn, m->value, m->conv, m->wide,
                             m->kv, m->key };
    size_t i = 0;
    while (i < sizeof rows / sizeof rows[0] && rows[i] > 0 &&
           rows[i] <= INT32_MAX / (2 * CHUNK)) {
        i++;
    }
    return i == sizeof rows / sizeof rows[0] &&
           m->value <= INT32_MAX / m->dstate &&
           m->heads <= INT32_MAX / m->capacity;
}

static bool config_valid(const struct llm * m) {
    const int32_t widths[] = { m->dim, m->ffn, m->value, m->wide };
    bool fits = m->layers > 0 && m->heads > 0 && m->groups > 0 &&
                m->heads % m->groups == 0 && m->head > 0 && m->rot > 0 &&
                m->rot <= m->head && m->dstate > 0 && m->scans > 0 &&
                m->vheads > 0 && m->vheads % m->scans == 0 &&
                m->kernel > 1 && m->interval > 0 && m->had > 0 &&
                (m->had & (m->had - 1)) == 0 && m->capacity > 0 &&
                m->vocab > 0 && m->eps > 0.0f && m->rope_base > 0.0f &&
                m->type_count >= m->vocab && m->merges.key != NULL &&
                shapes_fit(m) && signs_fit(m);
    for (size_t i = 0; i < sizeof widths / sizeof widths[0]; i++) {
        fits = fits && widths[i] % m->had == 0 && widths[i] % BLOCK == 0 &&
               signs_for(m, widths[i]) != NULL;
    }
    return fits;
}

static void gdn_open(struct llm * m, struct layer * y, int32_t l) {
    y->qkv = ternary(m, "blk.%d.attn_qkv.weight", l, m->dim, m->conv);
    y->z = ternary(m, "blk.%d.attn_gate.weight", l, m->dim, m->value);
    y->out = ternary(m, "blk.%d.ssm_out.weight", l, m->value, m->dim);
    y->beta = floats_at(m, "blk.%d.ssm_beta.weight", l, m->dim, m->vheads);
    y->alpha = floats_at(m, "blk.%d.ssm_alpha.weight", l, m->dim,
                         m->vheads);
    y->conv_w = floats_at(m, "blk.%d.ssm_conv1d.weight", l, m->kernel,
                          m->conv);
    y->dt = floats_at(m, "blk.%d.ssm_dt.bias", l, m->vheads, 0);
    y->a = floats_at(m, "blk.%d.ssm_a", l, m->vheads, 0);
    y->scan_norm = floats_at(m, "blk.%d.ssm_norm.weight", l, m->dstate, 0);
    y->conv = calloc((size_t)m->conv * (size_t)(m->kernel - 1),
                     sizeof(float));
    y->state = calloc((size_t)m->vheads * (size_t)m->dstate *
                      (size_t)m->dstate, sizeof(float));
    m->faults += y->conv != NULL && y->state != NULL ? 0 : 1;
}

static void attention_open(struct llm * m, struct layer * y, int32_t l) {
    const size_t cache = (size_t)m->capacity * (size_t)m->kv;
    y->q = ternary(m, "blk.%d.attn_q.weight", l, m->dim, 2 * m->wide);
    y->k = ternary(m, "blk.%d.attn_k.weight", l, m->dim, m->kv);
    y->v = ternary(m, "blk.%d.attn_v.weight", l, m->dim, m->kv);
    y->out = ternary(m, "blk.%d.attn_output.weight", l, m->wide, m->dim);
    y->q_norm = floats_at(m, "blk.%d.attn_q_norm.weight", l, m->head, 0);
    y->k_norm = floats_at(m, "blk.%d.attn_k_norm.weight", l, m->head, 0);
    y->keys = calloc(cache, sizeof(_Float16));
    y->values = calloc(cache, sizeof(_Float16));
    m->faults += y->keys != NULL && y->values != NULL ? 0 : 1;
}

static void layer_open(struct llm * m, int32_t l) {
    struct layer * y = &m->layer[l];
    y->attn_norm = floats_at(m, "blk.%d.attn_norm.weight", l, m->dim, 0);
    y->post_norm = floats_at(m, "blk.%d.post_attention_norm.weight", l,
                             m->dim, 0);
    y->up = ternary(m, "blk.%d.ffn_up.weight", l, m->dim, m->ffn);
    y->gate = ternary(m, "blk.%d.ffn_gate.weight", l, m->dim, m->ffn);
    y->down = ternary(m, "blk.%d.ffn_down.weight", l, m->ffn, m->dim);
    if (recurrent(m, l)) {
        gdn_open(m, y, l);
    } else {
        attention_open(m, y, l);
    }
}

static float * carve(float ** at, int32_t count) {
    float * p = *at;
    *at += count;
    return p;
}

static void work_carve(struct llm * m, float * at) {
    struct work * w = &m->work;
    w->x = carve(&at, CHUNK * m->dim);
    w->normed = carve(&at, CHUNK * m->dim);
    w->contrib = carve(&at, CHUNK * m->dim);
    w->rotated = carve(&at, CHUNK * m->dim);
    w->mixed = carve(&at, CHUNK * m->conv);
    w->conv_out = carve(&at, CHUNK * m->conv);
    w->z = carve(&at, CHUNK * m->value);
    w->o = carve(&at, CHUNK * m->value);
    w->beta = carve(&at, CHUNK * m->vheads);
    w->alpha = carve(&at, CHUNK * m->vheads);
    w->gate = carve(&at, CHUNK * m->ffn);
    w->up = carve(&at, CHUNK * m->ffn);
    w->qfull = carve(&at, CHUNK * 2 * m->wide);
    w->q = carve(&at, CHUNK * m->wide);
    w->mix = carve(&at, CHUNK * m->wide);
    w->ks = carve(&at, CHUNK * m->kv);
    w->vs = carve(&at, CHUNK * m->kv);
    w->sk = carve(&at, m->vheads * m->dstate);
    w->d = carve(&at, m->vheads * m->dstate);
    w->scores = carve(&at, m->heads * m->capacity);
}

static void work_open(struct llm * m) {
    const int32_t widest = larger(larger(m->dim, m->ffn),
                                  larger(m->value, m->wide));
    const size_t row = 4 * (size_t)m->dim + 2 * (size_t)m->conv +
                       2 * (size_t)m->value + 2 * (size_t)m->vheads +
                       2 * (size_t)m->ffn + 4 * (size_t)m->wide +
                       2 * (size_t)m->kv;
    const size_t total = CHUNK * row +
                         2 * (size_t)m->vheads * (size_t)m->dstate +
                         (size_t)m->heads * (size_t)m->capacity;
    m->block = malloc(total * sizeof(float));
    m->quant = malloc((size_t)widest / BLOCK * sizeof(struct quant));
    m->picks = malloc((size_t)m->vocab * sizeof(struct pick));
    m->ids = malloc((size_t)m->capacity * sizeof(int32_t));
    m->logits = calloc((size_t)m->vocab, sizeof(float));
    if (m->block != NULL) {
        work_carve(m, m->block);
    }
#ifdef BLAS
    m->slab = malloc((size_t)SLAB * (size_t)widest * sizeof(float));
    m->faults += m->slab != NULL ? 0 : 1;
#endif
    m->faults += m->block != NULL && m->quant != NULL && m->picks != NULL &&
                 m->ids != NULL && m->logits != NULL ? 0 : 1;
}

static void trits_build(struct llm * m) {
    const int32_t pow3[5] = { 1, 3, 9, 27, 81 };
    for (int32_t n = 0; n < 5; n++) {
        for (int32_t byte = 0; byte < VALUES; byte++) {
            m->trit[n][byte] =
                (float)((((byte * pow3[n]) & 0xff) * 3) >> 8) - 1.0f;
        }
    }
}

static void model_read(struct llm * m, int32_t context) {
    m->cursor = m->file + 24;
    m->alignment = 32;
    m->random = 0x9E3779B97F4A7C15ull;
    trits_build(m);
    metadata_read(m, le64(m->file + 16));
    tensors_skip(m);
    config_derive(m, context);
    m->faults += config_valid(m) ? 0 : 1;
    m->layer = m->faults == 0 ?
               calloc((size_t)m->layers, sizeof(struct layer)) : NULL;
    m->faults += m->layer != NULL ? 0 : 1;
    for (int32_t l = 0; l < m->layers && m->faults == 0; l++) {
        layer_open(m, l);
    }
    if (m->faults == 0) {
        m->embed = ternary(m, "token_embd.weight", 0, m->dim, m->vocab);
        m->unembed = tensor_offset(m, "output.weight", PTQ1_0, m->dim,
                                   m->vocab) != UINT64_MAX ?
                     ternary(m, "output.weight", 0, m->dim, m->vocab) :
                     m->embed;
        m->output_norm = floats_at(m, "output_norm.weight", 0, m->dim, 0);
        work_open(m);
    }
}

static bool model_map(struct llm * m, const char * path) {
    struct stat info = { 0 };
    const int fd = open(path, O_RDONLY);
    const bool sized = fd >= 0 && fstat(fd, &info) == 0 &&
                       info.st_size > 24;
    void * map = sized ? mmap(NULL, (size_t)info.st_size, PROT_READ,
                              MAP_PRIVATE, fd, 0) : MAP_FAILED;
    if (fd >= 0) {
        close(fd);
    }
    m->file = map != MAP_FAILED ? map : NULL;
    m->size = m->file != NULL ? (size_t)info.st_size : 0;
    return m->file != NULL && memcmp(m->file, "GGUF", 4) == 0 &&
           gguf_valid(m);
}

static int32_t threads_default(void) {
    int32_t cores = (int32_t)sysconf(_SC_NPROCESSORS_ONLN);
#ifdef __APPLE__
    int physical = 0;
    size_t size = sizeof physical;
    if (sysctlbyname("hw.physicalcpu", &physical, &size, NULL, 0) == 0) {
        cores = physical;
    }
#endif
    return cores * 3 / 4 > 1 ? cores * 3 / 4 : 1;
}

static void drain(struct llm * m) {
    struct pool * p = &m->pool;
    int32_t begin = atomic_fetch_add(&p->next, p->chunk);
    while (begin < p->items) {
        const int32_t end = begin + p->chunk < p->items ?
                            begin + p->chunk : p->items;
        p->run(m, p->job, begin, end);
        begin = atomic_fetch_add(&p->next, p->chunk);
    }
}

static bool moved(struct pool * p, uint64_t seen) {
    return atomic_load(&p->generation) != seen || atomic_load(&p->stop);
}

static void * worker(void * argument) {
    struct llm * m = argument;
    struct pool * p = &m->pool;
    uint64_t seen = 0;
    while (!atomic_load(&p->stop)) {
        int32_t spins = 0;
        while (spins < SPINS && !moved(p, seen)) {
            spins++;
        }
        if (!moved(p, seen)) {
            pthread_mutex_lock(&p->lock);
            while (!moved(p, seen)) {
                pthread_cond_wait(&p->wake, &p->lock);
            }
            pthread_mutex_unlock(&p->lock);
        }
        if (!atomic_load(&p->stop)) {
            seen = atomic_load(&p->generation);
            drain(m);
            atomic_fetch_sub(&p->busy, 1);
        }
    }
    return NULL;
}

static void parallel(struct llm * m, task run, const void * job,
                     int32_t items, int64_t work) {
    struct pool * p = &m->pool;
    const int32_t chunk = items / (p->count * 4);
    if (p->count <= 1 || items < 2 || work < SMALL) {
        run(m, job, 0, items);
    } else {
        p->run = run;
        p->job = job;
        p->items = items;
        p->chunk = chunk > 1 ? chunk : 1;
        atomic_store(&p->next, 0);
        atomic_store(&p->busy, p->count - 1);
        pthread_mutex_lock(&p->lock);
        atomic_fetch_add(&p->generation, 1);
        pthread_cond_broadcast(&p->wake);
        pthread_mutex_unlock(&p->lock);
        drain(m);
        while (atomic_load(&p->busy) > 0) {
        }
    }
}

static void pool_open(struct llm * m, int32_t threads) {
    struct pool * p = &m->pool;
    p->count = threads > 0 ? threads : threads_default();
    p->threads = calloc((size_t)p->count, sizeof(pthread_t));
    pthread_mutex_init(&p->lock, NULL);
    pthread_cond_init(&p->wake, NULL);
    int32_t started = 1;
    while (p->threads != NULL && started < p->count &&
           pthread_create(&p->threads[started], NULL, worker, m) == 0) {
        started++;
    }
    p->count = p->threads != NULL ? started : 1;
}

static void pool_close(struct pool * p) {
    pthread_mutex_lock(&p->lock);
    atomic_store(&p->stop, true);
    pthread_cond_broadcast(&p->wake);
    pthread_mutex_unlock(&p->lock);
    for (int32_t i = 1; i < p->count; i++) {
        pthread_join(p->threads[i], NULL);
    }
    free(p->threads);
    pthread_mutex_destroy(&p->lock);
    pthread_cond_destroy(&p->wake);
}

struct llm * llm_open(const char * path, int32_t context, int32_t threads) {
    struct llm * m = calloc(1, sizeof *m);
    const bool mapped = m != NULL && model_map(m, path);
    if (mapped) {
        model_read(m, context);
    }
    if (mapped && m->faults == 0) {
        pool_open(m, threads);
    }
    const bool ready = mapped && m->faults == 0;
    if (!ready) {
        llm_close(m);
    }
    return ready ? m : NULL;
}

static void layers_free(struct llm * m) {
    for (int32_t l = 0; m->layer != NULL && l < m->layers; l++) {
        free(m->layer[l].conv);
        free(m->layer[l].state);
        free(m->layer[l].keys);
        free(m->layer[l].values);
    }
    free(m->layer);
}

void llm_close(struct llm * m) {
    if (m != NULL) {
        if (m->pool.threads != NULL) {
            pool_close(&m->pool);
        }
        layers_free(m);
        table_close(&m->vocabulary);
        table_close(&m->merges);
        free(m->token_text);
        free(m->token_size);
        free(m->token_type);
        free(m->signs);
        free(m->quant);
        free(m->slab);
        free(m->block);
        free(m->picks);
        free(m->ids);
        free(m->logits);
        free(m->fed.data);
        if (m->file != NULL) {
            munmap((void *)m->file, m->size);
        }
        free(m);
    }
}

static float silu(float x) {
    return x / (1.0f + expf(-x));
}

static float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static float softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

static float dot(const float * restrict a, const float * restrict b,
                 int32_t n) {
    #pragma clang fp reassociate(on)
    float sum = 0.0f;
    for (int32_t i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

static float dot_half(const float * restrict a, const _Float16 * restrict b,
                      int32_t n) {
    #pragma clang fp reassociate(on)
    float sum = 0.0f;
    for (int32_t i = 0; i < n; i++) {
        sum += a[i] * (float)b[i];
    }
    return sum;
}

static void norm(float * y, const float * x, const float * weight,
                 int32_t rows, int32_t n, float eps) {
    for (int32_t r = 0; r < rows; r++) {
        const float * in = x + r * n;
        const float gain = 1.0f / sqrtf(dot(in, in, n) / (float)n + eps);
        for (int32_t i = 0; i < n; i++) {
            y[r * n + i] = in[i] * gain * weight[i];
        }
    }
}

static void unit(float * x, int32_t rows, int32_t n, float eps) {
    for (int32_t r = 0; r < rows; r++) {
        float * row = x + r * n;
        const float gain = 1.0f / sqrtf(dot(row, row, n) + eps);
        for (int32_t i = 0; i < n; i++) {
            row[i] *= gain;
        }
    }
}

static void add(float * x, const float * y, int32_t n) {
    for (int32_t i = 0; i < n; i++) {
        x[i] += y[i];
    }
}

static void butterfly(float * x, int32_t n) {
    for (int32_t h = 1; h < n; h <<= 1) {
        for (int32_t i = 0; i < n; i += 2 * h) {
            for (int32_t j = i; j < i + h; j++) {
                const float a = x[j];
                const float b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
}

static void rotate(const struct llm * m, float * y, const float * x,
                   int32_t width, bool inverse) {
    const float * signs = signs_for(m, width);
    const float scale = 1.0f / sqrtf((float)m->had);
    for (int32_t i = 0; i < width; i++) {
        y[i] = x[i] * scale * (inverse ? 1.0f : signs[i]);
    }
    for (int32_t at = 0; at < width; at += m->had) {
        butterfly(y + at, m->had);
    }
    for (int32_t i = 0; i < width && inverse; i++) {
        y[i] *= signs[i];
    }
}

static int32_t trit_position(int32_t b, int32_t n) {
    return b < 16 ? b + 16 * n : b < 24 ? 80 + (b - 16) + 8 * n :
           120 + (b - 24) + 2 * n;
}

static float block_scale(const uint8_t * block) {
    _Float16 scale;
    memcpy(&scale, block + PACKED, sizeof scale);
    return (float)scale;
}

static void quant_block(struct quant * q, const float * x) {
    float most = 0.0f;
    for (int32_t i = 0; i < BLOCK; i++) {
        most = fmaxf(most, fabsf(x[i]));
    }
    const float inverse = most > 0.0f ? 127.0f / most : 0.0f;
    memset(q->x, 0, sizeof q->x);
    q->scale = most / 127.0f;
    q->sum = 0;
    for (int32_t b = 0; b < PACKED; b++) {
        for (int32_t n = 0; n < (b < 24 ? 5 : 4); n++) {
            const int8_t v = (int8_t)lrintf(x[trit_position(b, n)] *
                                            inverse);
            q->x[n * LANES + b] = v;
            q->sum += v;
        }
    }
}

static void quant_blocks(struct llm * m, const void * job, int32_t begin,
                         int32_t end) {
    const float * x = job;
    for (int32_t s = begin; s < end; s++) {
        quant_block(&m->quant[s], x + (size_t)s * BLOCK);
    }
}

static void quantize(struct llm * m, const float * x, int32_t rows,
                     int32_t width) {
    if (rows == 1) {
        parallel(m, quant_blocks, x, width / BLOCK, (int64_t)width * 8);
    }
}

#ifdef VNNI

static __m256i block_dot(const uint8_t * block, const struct quant * q) {
    const __m256i bytes = _mm256_maskz_loadu_epi8(0x3FFFFFF, block);
    const __m256i low = _mm256_set1_epi16(0x00FF);
    const __m256i high = _mm256_set1_epi16((short)0xFF00);
    const __m256i three = _mm256_set1_epi16(3);
    __m256i even = _mm256_and_si256(bytes, low);
    __m256i odd = _mm256_srli_epi16(bytes, 8);
    __m256i sum = _mm256_setr_epi32(-q->sum, 0, 0, 0, 0, 0, 0, 0);
    for (int32_t n = 0; n < DIGITS; n++) {
        even = _mm256_mullo_epi16(even, three);
        odd = _mm256_mullo_epi16(odd, three);
        const __m256i digits = _mm256_or_si256(_mm256_srli_epi16(even, 8),
                                               _mm256_and_si256(odd, high));
        even = _mm256_and_si256(even, low);
        odd = _mm256_and_si256(odd, low);
        sum = _mm256_dpbusd_epi32(sum, digits,
            _mm256_loadu_si256((const __m256i *)(q->x + n * LANES)));
    }
    return sum;
}

static float row_sum(const struct llm * m, const uint8_t * row,
                     int32_t segments) {
    __m256 sum = _mm256_setzero_ps();
    for (int32_t s = 0; s < segments; s++) {
        const uint8_t * block = row + s * BLOCK_BYTES;
        const __m256 scale =
            _mm256_set1_ps(block_scale(block) * m->quant[s].scale);
        sum = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(block_dot(block, &m->quant[s])), scale, sum);
    }
    const __m128 half = _mm_add_ps(_mm256_castps256_ps128(sum),
                                   _mm256_extractf128_ps(sum, 1));
    const __m128 pair = _mm_add_ps(half, _mm_movehl_ps(half, half));
    return _mm_cvtss_f32(_mm_add_ss(pair, _mm_movehdup_ps(pair)));
}

#else

static int32_t block_dot(const uint8_t * block, const struct quant * q) {
    uint8_t packed[LANES] = { 0 };
    int8_t digits[DIGITS * LANES];
    int32_t sum = -q->sum;
    memcpy(packed, block, PACKED);
    for (int32_t n = 0; n < DIGITS; n++) {
        for (int32_t b = 0; b < LANES; b++) {
            const uint16_t w = (uint16_t)(packed[b] * 3);
            digits[n * LANES + b] = (int8_t)(w >> 8);
            packed[b] = (uint8_t)w;
        }
    }
    for (int32_t i = 0; i < DIGITS * LANES; i++) {
        sum += digits[i] * q->x[i];
    }
    return sum;
}

static float row_sum(const struct llm * m, const uint8_t * row,
                     int32_t segments) {
    float sum = 0.0f;
    for (int32_t s = 0; s < segments; s++) {
        const uint8_t * block = row + s * BLOCK_BYTES;
        sum += (float)block_dot(block, &m->quant[s]) * block_scale(block) *
               m->quant[s].scale;
    }
    return sum;
}

#endif

struct product {
    float * out;
    const uint8_t * w;
    const float * x;
    int32_t rows;
    int32_t outs;
    int32_t width;
};

struct layer_rows {
    struct layer * y;
    int32_t rows;
};

static void product_rows(struct llm * m, const void * job, int32_t begin,
                         int32_t end) {
    const struct product * p = job;
    const int32_t segments = p->width / BLOCK;
    for (int32_t r = begin; r < end; r++) {
        p->out[r] = row_sum(m, p->w + (size_t)r * segments * BLOCK_BYTES,
                            segments);
    }
}

static void dequant(const struct llm * m, float * out, const uint8_t * row,
                    int32_t width) {
    for (int32_t s = 0; s < width / BLOCK; s++) {
        const uint8_t * block = row + s * BLOCK_BYTES;
        const float scale = block_scale(block);
        for (int32_t b = 0; b < PACKED; b++) {
            for (int32_t n = 0; n < (b < 24 ? 5 : 4); n++) {
                out[s * BLOCK + trit_position(b, n)] =
                    m->trit[n][block[b]] * scale;
            }
        }
    }
}

static void quad_dots(float * out, const float * const w[4],
                      const float * const x[4], int32_t width) {
    #pragma clang fp reassociate(on)
    float sum[16] = { 0 };
    for (int32_t i = 0; i < width; i++) {
        for (int32_t a = 0; a < 4; a++) {
            for (int32_t b = 0; b < 4; b++) {
                sum[a * 4 + b] += w[a][i] * x[b][i];
            }
        }
    }
    memcpy(out, sum, sizeof sum);
}

static void quad_store(const struct product * p, const float * sums,
                       int32_t row, int32_t first, int32_t count) {
    for (int32_t a = 0; a < 4 && a < count; a++) {
        for (int32_t b = 0; b < 4 && row + b < p->rows; b++) {
            p->out[(size_t)(row + b) * p->outs + first + a] = sums[a * 4 + b];
        }
    }
}

static void quad_rows(const struct product * p, float (* weights)[p->width],
                      int32_t first, int32_t count) {
    const float * w[4];
    const float * x[4];
    float sums[16];
    for (int32_t a = 0; a < 4; a++) {
        w[a] = weights[a < count ? a : 0];
    }
    for (int32_t row = 0; row < p->rows; row += 4) {
        for (int32_t b = 0; b < 4; b++) {
            x[b] = p->x + (size_t)(row + b < p->rows ? row + b : row) *
                   p->width;
        }
        quad_dots(sums, w, x, p->width);
        quad_store(p, sums, row, first, count);
    }
}

static void product_tiles(struct llm * m, const void * job, int32_t begin,
                          int32_t end) {
    const struct product * p = job;
    const size_t bytes = (size_t)(p->width / BLOCK) * BLOCK_BYTES;
    float weights[TILE][p->width];
    for (int32_t t = begin; t < end; t++) {
        const int32_t first = t * TILE;
        const int32_t count = p->outs - first < TILE ? p->outs - first : TILE;
        for (int32_t j = 0; j < count; j++) {
            dequant(m, weights[j], p->w + (size_t)(first + j) * bytes,
                    p->width);
        }
        for (int32_t g = 0; g < count; g += 4) {
            quad_rows(p, weights + g, first + g, count - g);
        }
    }
}

struct slab_rows {
    const struct product * p;
    int32_t first;
};

static void slab_dequant(struct llm * m, const void * job, int32_t begin,
                         int32_t end) {
    const struct slab_rows * s = job;
    const size_t bytes = (size_t)(s->p->width / BLOCK) * BLOCK_BYTES;
    for (int32_t r = begin; r < end; r++) {
        dequant(m, m->slab + (size_t)r * s->p->width,
                s->p->w + (size_t)(s->first + r) * bytes, s->p->width);
    }
}

static void product_slabs(struct llm * m, const struct product * p) {
    for (int32_t first = 0; first < p->outs; first += SLAB) {
        const int32_t count = p->outs - first < SLAB ? p->outs - first :
                              SLAB;
        const struct slab_rows s = { .p = p, .first = first };
        parallel(m, slab_dequant, &s, count, (int64_t)count * p->width * 4);
#ifdef BLAS
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, p->rows, count,
                    p->width, 1.0f, p->x, p->width, m->slab, p->width,
                    0.0f, p->out + first, p->outs);
#endif
    }
}

static void matmul(struct llm * m, float * out, const uint8_t * w,
                   const float * x, int32_t rows, int32_t outs,
                   int32_t width) {
    const struct product p = { .out = out, .w = w, .x = x, .rows = rows,
                               .outs = outs, .width = width };
    const int64_t work = (int64_t)rows * outs * width;
    if (rows == 1) {
        parallel(m, product_rows, &p, outs, work);
    } else if (m->slab != NULL) {
        product_slabs(m, &p);
    } else {
        parallel(m, product_tiles, &p, (outs + TILE - 1) / TILE, work);
    }
}

static void matvec_f32(float * out, const float * w, const float * x,
                       int32_t rows, int32_t outs, int32_t width) {
    for (int32_t r = 0; r < rows; r++) {
        for (int32_t o = 0; o < outs; o++) {
            out[r * outs + o] = dot(w + (size_t)o * width,
                                    x + (size_t)r * width, width);
        }
    }
}

static void project(struct llm * m, float * out, const uint8_t * w,
                    float * x, int32_t rows, int32_t outs, int32_t width) {
    for (int32_t r = 0; r < rows; r++) {
        rotate(m, x + (size_t)r * width, x + (size_t)r * width, width,
               false);
    }
    quantize(m, x, rows, width);
    matmul(m, out, w, x, rows, outs, width);
}

struct gating {
    float * out;
    const float * a;
    const float * b;
};

static void gated_rows(struct llm * m, const void * job, int32_t begin,
                       int32_t end) {
    const struct gating * g = job;
    (void)m;
    for (int32_t i = begin; i < end; i++) {
        g->out[i] = g->a[i] * silu(g->b[i]);
    }
}

static void gated(struct llm * m, float * out, const float * a,
                  const float * b, int32_t n) {
    const struct gating g = { .out = out, .a = a, .b = b };
    parallel(m, gated_rows, &g, n, (int64_t)n * 16);
}

static float conv_input(const struct llm * m, const struct layer * y,
                        int32_t t, int32_t ch) {
    return t >= 0 ? m->work.mixed[(size_t)t * m->conv + ch] :
           y->conv[(size_t)(t + m->kernel - 1) * m->conv + ch];
}

static void conv_channels(struct llm * m, const void * job, int32_t begin,
                          int32_t end) {
    const struct layer_rows * j = job;
    struct layer * y = j->y;
    const int32_t rows = j->rows;
    const int32_t c = m->conv;
    const int32_t k = m->kernel;
    for (int32_t ch = begin; ch < end; ch++) {
        const float * w = y->conv_w + ch * k;
        for (int32_t r = 0; r < rows; r++) {
            float sum = 0.0f;
            for (int32_t j = 0; j < k; j++) {
                sum += conv_input(m, y, r - (k - 1) + j, ch) * w[j];
            }
            m->work.conv_out[(size_t)r * c + ch] = silu(sum);
        }
        for (int32_t j = 0; j < k - 1; j++) {
            y->conv[(size_t)j * c + ch] =
                conv_input(m, y, rows - (k - 1) + j, ch);
        }
    }
}

static void convolve(struct llm * m, struct layer * y, int32_t rows) {
    const struct layer_rows job = { .y = y, .rows = rows };
    parallel(m, conv_channels, &job, m->conv,
             (int64_t)rows * m->conv * (m->kernel + 16));
}

static void delta(const struct llm * m, const struct layer * y, int32_t h,
                  int32_t r) {
    const struct work * w = &m->work;
    const int32_t n = m->dstate;
    const int32_t hk = h % m->scans;
    const int32_t gate = r * m->vheads + h;
    const float scale = 1.0f / sqrtf((float)n);
    const float * row = w->conv_out + (size_t)r * m->conv;
    const float * q = row + hk * n;
    const float * k = row + m->key + hk * n;
    const float * v = row + 2 * m->key + h * n;
    const float decay = expf(softplus(w->alpha[gate] + y->dt[h]) *
                             y->a[h]);
    const float beta = sigmoid(w->beta[gate]);
    float * s = y->state + (size_t)h * n * n;
    float * o = w->o + (size_t)r * m->value + h * n;
    float * sk = w->sk + h * n;
    float * d = w->d + h * n;
    for (int32_t j = 0; j < n; j++) {
        sk[j] = 0.0f;
        o[j] = 0.0f;
    }
    for (int32_t i = 0; i < n; i++) {
        for (int32_t j = 0; j < n; j++) {
            s[i * n + j] *= decay;
            sk[j] += s[i * n + j] * k[i];
        }
    }
    for (int32_t j = 0; j < n; j++) {
        d[j] = beta * (v[j] - sk[j]);
    }
    for (int32_t i = 0; i < n; i++) {
        const float qi = q[i] * scale;
        for (int32_t j = 0; j < n; j++) {
            s[i * n + j] += k[i] * d[j];
            o[j] += s[i * n + j] * qi;
        }
    }
}

static void scan_heads(struct llm * m, const void * job, int32_t begin,
                       int32_t end) {
    const struct layer_rows * j = job;
    for (int32_t h = begin; h < end; h++) {
        for (int32_t r = 0; r < j->rows; r++) {
            delta(m, j->y, h, r);
        }
    }
}

static void group(const struct llm * m, float * y, const float * x) {
    const int32_t rep = m->vheads / m->scans;
    const size_t bytes = (size_t)m->dstate * sizeof(float);
    for (int32_t k = 0; k < m->scans; k++) {
        for (int32_t r = 0; r < rep; r++) {
            memcpy(y + m->dstate * (r + rep * k),
                   x + m->dstate * (k + m->scans * r), bytes);
        }
    }
}

static void gdn(struct llm * m, struct layer * y, int32_t rows) {
    struct work * w = &m->work;
    const int32_t n = m->dstate;
    const struct layer_rows job = { .y = y, .rows = rows };
    matmul(m, w->mixed, y->qkv, w->rotated, rows, m->conv, m->dim);
    matmul(m, w->z, y->z, w->rotated, rows, m->value, m->dim);
    matvec_f32(w->beta, y->beta, w->normed, rows, m->vheads, m->dim);
    matvec_f32(w->alpha, y->alpha, w->normed, rows, m->vheads, m->dim);
    convolve(m, y, rows);
    for (int32_t r = 0; r < rows; r++) {
        unit(w->conv_out + (size_t)r * m->conv, 2 * m->scans, n, m->eps);
    }
    parallel(m, scan_heads, &job, m->vheads,
             (int64_t)rows * m->vheads * n * n * 4);
    norm(w->o, w->o, y->scan_norm, rows * m->vheads, n, m->eps);
    gated(m, w->o, w->o, w->z, rows * m->value);
    for (int32_t r = 0; r < rows && m->grouped != 0; r++) {
        group(m, w->z + (size_t)r * m->value, w->o + (size_t)r * m->value);
    }
    project(m, w->contrib, y->out, m->grouped != 0 ? w->z : w->o, rows,
            m->dim, m->value);
}

static void rope(const struct llm * m, float * x, int32_t heads,
                 int32_t position) {
    const int32_t half = m->rot / 2;
    for (int32_t i = 0; i < half; i++) {
        const float angle = (float)position *
                            powf(m->rope_base, -(float)(2 * i) /
                                 (float)m->rot);
        const float c = cosf(angle);
        const float s = sinf(angle);
        for (int32_t h = 0; h < heads; h++) {
            float * p = x + h * m->head;
            const float a = p[i];
            const float b = p[i + half];
            p[i] = a * c - b * s;
            p[i + half] = a * s + b * c;
        }
    }
}

static void attend(const struct llm * m, const struct layer * y, int32_t h,
                   int32_t r) {
    const struct work * w = &m->work;
    float * scores = w->scores + (size_t)h * m->capacity;
    const size_t at = (size_t)(h / (m->heads / m->groups)) * m->head;
    const size_t row = (size_t)r * m->wide + (size_t)h * m->head;
    const int32_t last = m->position + r;
    const float * q = w->q + row;
    const float * gate = w->qfull + row + row + m->head;
    const float scale = 1.0f / sqrtf((float)m->head);
    float * out = w->mix + row;
    float peak = -INFINITY;
    float total = 0.0f;
    for (int32_t t = 0; t <= last; t++) {
        scores[t] = scale * dot_half(q, y->keys + (size_t)t * m->kv + at,
                                     m->head);
        peak = fmaxf(peak, scores[t]);
    }
    for (int32_t t = 0; t <= last; t++) {
        scores[t] = expf(scores[t] - peak);
        total += scores[t];
    }
    for (int32_t i = 0; i < m->head; i++) {
        out[i] = 0.0f;
    }
    for (int32_t t = 0; t <= last; t++) {
        const _Float16 * v = y->values + (size_t)t * m->kv + at;
        const float p = scores[t] / total;
        for (int32_t i = 0; i < m->head; i++) {
            out[i] += p * (float)v[i];
        }
    }
    for (int32_t i = 0; i < m->head; i++) {
        out[i] *= sigmoid(gate[i]);
    }
}

static void attend_heads(struct llm * m, const void * job, int32_t begin,
                         int32_t end) {
    const struct layer_rows * j = job;
    for (int32_t h = begin; h < end; h++) {
        for (int32_t r = 0; r < j->rows; r++) {
            attend(m, j->y, h, r);
        }
    }
}

static void attention(struct llm * m, struct layer * y, int32_t rows) {
    struct work * w = &m->work;
    const struct layer_rows job = { .y = y, .rows = rows };
    _Float16 * keys = y->keys + (size_t)m->position * m->kv;
    _Float16 * values = y->values + (size_t)m->position * m->kv;
    matmul(m, w->qfull, y->q, w->rotated, rows, 2 * m->wide, m->dim);
    matmul(m, w->ks, y->k, w->rotated, rows, m->kv, m->dim);
    matmul(m, w->vs, y->v, w->rotated, rows, m->kv, m->dim);
    for (int32_t j = 0; j < rows * m->heads; j++) {
        memcpy(w->q + (size_t)j * m->head,
               w->qfull + (size_t)2 * j * m->head,
               (size_t)m->head * sizeof(float));
    }
    norm(w->q, w->q, y->q_norm, rows * m->heads, m->head, m->eps);
    norm(w->ks, w->ks, y->k_norm, rows * m->groups, m->head, m->eps);
    for (int32_t r = 0; r < rows; r++) {
        rope(m, w->q + (size_t)r * m->wide, m->heads,
             m->position + m->gap + r);
        rope(m, w->ks + (size_t)r * m->kv, m->groups,
             m->position + m->gap + r);
    }
    for (int32_t i = 0; i < rows * m->kv; i++) {
        keys[i] = (_Float16)w->ks[i];
        values[i] = (_Float16)w->vs[i];
    }
    parallel(m, attend_heads, &job, m->heads,
             (int64_t)rows * m->heads * (m->position + rows) * m->head * 2);
    project(m, w->contrib, y->out, w->mix, rows, m->dim, m->wide);
}

static void mlp(struct llm * m, const struct layer * y, int32_t rows) {
    struct work * w = &m->work;
    matmul(m, w->gate, y->gate, w->rotated, rows, m->ffn, m->dim);
    matmul(m, w->up, y->up, w->rotated, rows, m->ffn, m->dim);
    gated(m, w->gate, w->up, w->gate, rows * m->ffn);
    project(m, w->contrib, y->down, w->gate, rows, m->dim, m->ffn);
}

static void normed(struct llm * m, const float * x, const float * weight,
                   int32_t rows) {
    struct work * w = &m->work;
    norm(w->normed, x, weight, rows, m->dim, m->eps);
    for (int32_t r = 0; r < rows; r++) {
        rotate(m, w->rotated + (size_t)r * m->dim,
               w->normed + (size_t)r * m->dim, m->dim, false);
    }
    quantize(m, w->rotated, rows, m->dim);
}

static void forward(struct llm * m, const int32_t * ids, int32_t rows,
                    float * logits) {
    struct work * w = &m->work;
    const size_t bytes = (size_t)(m->dim / BLOCK) * BLOCK_BYTES;
    for (int32_t r = 0; r < rows; r++) {
        float * x = w->x + (size_t)r * m->dim;
        dequant(m, x, m->embed + (size_t)ids[r] * bytes, m->dim);
        rotate(m, x, x, m->dim, true);
    }
    for (int32_t l = 0; l < m->layers; l++) {
        struct layer * y = &m->layer[l];
        normed(m, w->x, y->attn_norm, rows);
        if (recurrent(m, l)) {
            gdn(m, y, rows);
        } else {
            attention(m, y, rows);
        }
        add(w->x, w->contrib, rows * m->dim);
        normed(m, w->x, y->post_norm, rows);
        mlp(m, y, rows);
        add(w->x, w->contrib, rows * m->dim);
    }
    m->position += rows;
    if (logits != NULL) {
        normed(m, w->x + (size_t)(rows - 1) * m->dim, m->output_norm, 1);
        matmul(m, logits, m->unembed, w->rotated, 1, m->vocab, m->dim);
    }
}

int32_t llm_vocab(const struct llm * m) {
    return m->vocab;
}

int32_t llm_position(const struct llm * m) {
    return m->position;
}

int32_t llm_capacity(const struct llm * m) {
    return m->capacity;
}

int32_t llm_threads(const struct llm * m) {
    return m->pool.count;
}

void llm_reset(struct llm * m) {
    for (int32_t l = 0; l < m->layers; l++) {
        if (recurrent(m, l)) {
            memset(m->layer[l].conv, 0, (size_t)m->conv *
                   (size_t)(m->kernel - 1) * sizeof(float));
            memset(m->layer[l].state, 0, (size_t)m->vheads *
                   (size_t)m->dstate * (size_t)m->dstate * sizeof(float));
        }
    }
    m->position = 0;
    m->gap = 0;
    m->marked = 0;
    m->fed.length = 0;
}

static bool room_for(const struct llm * m, int32_t count) {
    return count <= m->capacity - m->position &&
           (int64_t)m->position + m->gap + count <= m->context;
}

bool llm_feed(struct llm * m, const int32_t * ids, int32_t count,
              float * logits) {
    int32_t valid = 0;
    while (valid < count && ids[valid] >= 0 && ids[valid] < m->vocab) {
        valid++;
    }
    const bool fits = count > 0 && valid == count && room_for(m, count);
    for (int32_t at = 0; at < count && fits; at += CHUNK) {
        const int32_t rows = count - at < CHUNK ? count - at : CHUNK;
        forward(m, ids + at, rows, at + rows == count ? logits : NULL);
    }
    return fits;
}

static bool letter(uint8_t c) {
    return (c | 32) >= 'a' && (c | 32) <= 'z' ? true : c >= 0x80;
}

static bool digit(uint8_t c) {
    return c >= '0' && c <= '9';
}

static bool space(uint8_t c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

static bool line(uint8_t c) {
    return c == '\n' || c == '\r';
}

static bool mark(uint8_t c) {
    return c != 0 && !letter(c) && !digit(c) && !space(c);
}

static int32_t run(const char * s, int32_t at, bool (* is)(uint8_t)) {
    int32_t end = at;
    while (s[end] != 0 && is((uint8_t)s[end])) {
        end++;
    }
    return end;
}

static int32_t quote_end(const char * s, int32_t at) {
    const char a = (char)(s[at + 1] | 32);
    const char b = s[at + 1] != 0 ? (char)(s[at + 2] | 32) : 0;
    int32_t end = 0;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') ||
        (a == 'l' && b == 'l')) {
        end = at + 3;
    } else if (a == 's' || a == 't' || a == 'm' || a == 'd') {
        end = at + 2;
    }
    return end;
}

static int32_t blank_end(const char * s, int32_t at) {
    const int32_t all = run(s, at, space);
    int32_t end = all;
    int32_t lines = 0;
    for (int32_t i = at; i < all; i++) {
        lines = line((uint8_t)s[i]) ? i + 1 : lines;
    }
    if (lines != 0) {
        end = lines;
    } else if (s[all] != 0 && all - at > 1) {
        end = all - 1;
    }
    return end;
}

static int32_t word_end(const char * s, int32_t at) {
    const uint8_t c = (uint8_t)s[at];
    const uint8_t next = (uint8_t)s[at + 1];
    int32_t end = 0;
    if (c == '\'' && quote_end(s, at) != 0) {
        end = quote_end(s, at);
    } else if (letter(c)) {
        end = run(s, at, letter);
    } else if (!digit(c) && !line(c) && letter(next)) {
        end = run(s, at + 1, letter);
    } else if (digit(c)) {
        end = at + 1;
    } else if (mark(c) || (c == ' ' && mark(next))) {
        end = run(s, run(s, at + (c == ' ' ? 1 : 0), mark), line);
    } else {
        end = blank_end(s, at);
    }
    return end > at ? end : at + 1;
}

static int32_t byte_write(uint8_t * out, uint8_t c) {
    const bool plain = (c >= 33 && c <= 126) || (c >= 161 && c != 173);
    uint32_t code = c;
    int32_t size = 1;
    if (!plain) {
        code = 256 + (c <= 32 ? c : c <= 160 ? c - 127 + 33 : 67);
    }
    if (code < 128) {
        out[0] = (uint8_t)code;
    } else {
        out[0] = (uint8_t)(0xC0 | code >> 6);
        out[1] = (uint8_t)(0x80 | (code & 63));
        size = 2;
    }
    return size;
}

static int32_t pair_rank(const struct llm * m, const uint8_t * text,
                         struct span a, struct span b) {
    uint8_t key[2 * WORD * 2 + 1];
    memcpy(key, text + a.at, (size_t)a.size);
    key[a.size] = ' ';
    memcpy(key + a.size + 1, text + b.at, (size_t)b.size);
    return table_find(&m->merges, key, a.size + 1 + b.size);
}

static int32_t pair_best(const struct llm * m, const uint8_t * text,
                         const struct span * parts, int32_t count,
                         int32_t * rank) {
    int32_t best = -1;
    *rank = -1;
    for (int32_t i = 0; i + 1 < count; i++) {
        const int32_t r = pair_rank(m, text, parts[i], parts[i + 1]);
        if (r >= 0 && (best < 0 || r < *rank)) {
            best = i;
            *rank = r;
        }
    }
    return best;
}

static int32_t pair_merge(const struct llm * m, const uint8_t * text,
                          struct span * parts, int32_t count, int32_t rank) {
    int32_t kept = 0;
    int32_t i = 0;
    while (i < count) {
        const bool join = i + 1 < count &&
                          pair_rank(m, text, parts[i], parts[i + 1]) == rank;
        parts[kept] = parts[i];
        parts[kept].size += join ? parts[i + 1].size : 0;
        kept++;
        i += join ? 2 : 1;
    }
    return kept;
}

static void emit(struct ids * to, int32_t id) {
    if (to->count < to->capacity) {
        to->out[to->count] = id;
    }
    to->count++;
}

static void word_encode(const struct llm * m, const char * s, int32_t size,
                        struct ids * to) {
    uint8_t text[WORD * 2];
    struct span parts[WORD];
    const int32_t n = size < WORD ? size : WORD;
    int32_t count = 0;
    int32_t used = 0;
    int32_t rank = 0;
    for (int32_t i = 0; i < n; i++) {
        const int32_t bytes = byte_write(text + used, (uint8_t)s[i]);
        parts[count++] = (struct span){ .at = used, .size = bytes };
        used += bytes;
    }
    const int32_t whole = table_find(&m->vocabulary, text, used);
    int32_t pick = whole >= 0 ? -1 : pair_best(m, text, parts, count, &rank);
    while (pick >= 0) {
        count = pair_merge(m, text, parts, count, rank);
        pick = pair_best(m, text, parts, count, &rank);
    }
    if (whole >= 0) {
        emit(to, whole);
    }
    for (int32_t i = 0; i < count && whole < 0; i++) {
        const int32_t id = table_find(&m->vocabulary, text + parts[i].at,
                                      parts[i].size);
        emit(to, id >= 0 ? id : 0);
    }
}

static int32_t special_at(const struct llm * m, const char * p,
                          int32_t * size) {
    const char * close = p[0] == '<' ? memchr(p, '>', strnlen(p, 40)) : NULL;
    const int32_t n = close != NULL ? (int32_t)(close - p) + 1 : 0;
    const int32_t id = n > 0 ?
                       table_find(&m->vocabulary, (const uint8_t *)p, n) : -1;
    const bool special = id >= 0 && (m->token_type[id] == 3 ||
                                     m->token_type[id] == 4);
    *size = n;
    return special ? id : -1;
}

static int32_t special_next(const struct llm * m, const char * s,
                            int32_t at) {
    int32_t size = 0;
    int32_t next = at;
    while (s[next] != 0 && special_at(m, s + next, &size) < 0) {
        next++;
    }
    return next;
}

int32_t llm_encode(const struct llm * m, const char * s, int32_t * ids,
                   int32_t capacity) {
    struct ids to = { .out = ids, .capacity = capacity };
    int32_t at = 0;
    while (s[at] != 0) {
        const int32_t stop = special_next(m, s, at);
        int32_t size = 0;
        while (at < stop) {
            const int32_t end = word_end(s, at);
            const int32_t far = end < stop ? end : stop;
            const int32_t cut = far - at > WORD ? at + WORD : far;
            word_encode(m, s + at, cut - at, &to);
            at = cut;
        }
        if (s[at] != 0) {
            emit(&to, special_at(m, s + at, &size));
            at += size;
        }
    }
    return to.count;
}

int32_t llm_text(const struct llm * m, int32_t id, char * text,
                 int32_t capacity) {
    const uint8_t * p = m->token_text[id];
    const bool raw = m->token_type[id] == 4;
    int32_t at = 0;
    int32_t i = 0;
    while ((m->token_type[id] == 1 || raw) && i < m->token_size[id] &&
           at + 1 < capacity) {
        const bool wide = !raw && p[i] >= 0xC0 && i + 1 < m->token_size[id];
        const uint32_t code = wide ? (uint32_t)(p[i] & 31) << 6 |
                              (p[i + 1] & 63) : p[i];
        uint8_t c = (uint8_t)code;
        if (code >= 256) {
            c = (uint8_t)(code - 256);
            c = c <= 32 ? c : c == 67 ? 173 : (uint8_t)(c - 33 + 127);
        }
        text[at++] = (char)c;
        i += wide ? 2 : 1;
    }
    text[at] = 0;
    return at;
}

bool llm_end(const struct llm * m, int32_t id) {
    return id < 0 || id >= m->vocab || m->token_type[id] == 3;
}

static float unit_random(struct llm * m) {
    m->random ^= m->random >> 12;
    m->random ^= m->random << 25;
    m->random ^= m->random >> 27;
    return (float)((m->random * 2685821657736338717ull) >> 40) / 16777216.0f;
}

static int pick_order(const void * a, const void * b) {
    const float x = ((const struct pick *)a)->p;
    const float y = ((const struct pick *)b)->p;
    return (x < y) - (x > y);
}

static int32_t nucleus(struct llm * m, const float * logits, float peak,
                       float temperature, float top_p, int32_t top_k) {
    int32_t count = 0;
    int32_t kept = 0;
    int32_t i = 0;
    float total = 0.0f;
    float sum = 0.0f;
    m->picks[0] = (struct pick){ .p = 0.0f, .id = 0 };
    for (int32_t id = 0; id < m->vocab; id++) {
        const float p = expf((logits[id] - peak) / temperature);
        if (p > 1e-6f) {
            m->picks[count++] = (struct pick){ .p = p, .id = id };
        }
    }
    qsort(m->picks, (size_t)count, sizeof(struct pick), pick_order);
    count = top_k > 0 && top_k < count ? top_k : count;
    for (int32_t k = 0; k < count; k++) {
        total += m->picks[k].p;
    }
    const float cut = (top_p > 0.0f && top_p < 1.0f ? top_p : 1.0f) * total;
    while (kept < count && sum < cut) {
        sum += m->picks[kept++].p;
    }
    const float target = unit_random(m) * sum;
    float running = m->picks[0].p;
    while (i + 1 < kept && running < target) {
        running += m->picks[++i].p;
    }
    return m->picks[i].id;
}

int32_t llm_sample(struct llm * m, const float * logits, float temperature,
                   float top_p, int32_t top_k) {
    int32_t best = 0;
    for (int32_t id = 1; id < m->vocab; id++) {
        best = logits[id] > logits[best] ? id : best;
    }
    return temperature > 0.0f ?
           nucleus(m, logits, logits[best], temperature, top_p, top_k) :
           best;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void synthetic(int32_t * ids, int32_t count, int32_t base,
                      int32_t step) {
    for (int32_t k = 0; k < count; k++) {
        ids[k] = base + (int32_t)((int64_t)k * step % 9000);
    }
}

static double rung_round(struct llm * m, const int32_t * deep, int32_t depth,
                         const int32_t * prompt, float * logits,
                         bool warm) {
    llm_reset(m);
    const double t0 = now();
    const bool laid = depth == 0 || llm_feed(m, deep, depth, NULL);
    const double t1 = now();
    const bool read = laid && llm_feed(m, prompt, READ, logits);
    const double t2 = now();
    int32_t token = llm_sample(m, logits, 0.0f, 0.0f, 0);
    int32_t written = 0;
    while (read && written < WRITE && llm_feed(m, &token, 1, logits)) {
        token = llm_sample(m, logits, 0.0f, 0.0f, 0);
        written++;
    }
    const double t3 = now();
    if (written == WRITE) {
        printf("%sd%d lay %.1f t/s, pp%d %.1f t/s, tg%d %.1f t/s, %.1f s\n",
               warm ? "warm-up " : "", depth,
               depth > 0 ? depth / (t1 - t0) : 0.0, READ,
               (double)READ / (t2 - t1), WRITE, (double)WRITE / (t3 - t2),
               t3 - t0);
    } else {
        printf("%sd%d refused: holds %d of %d tokens\n", warm ? "warm-up " :
               "", depth, llm_position(m), depth + READ + WRITE);
    }
    fflush(stdout);
    return t3 - t0;
}

static double rung(struct llm * m, const int32_t * deep, int32_t depth,
                   const int32_t * prompt, float * logits, int32_t rounds) {
    double slowest = 0.0;
    for (int64_t round = 0; round <= rounds; round++) {
        const double took = rung_round(m, deep, depth, prompt, logits,
                                       round == 0);
        slowest = took > slowest ? took : slowest;
    }
    return slowest;
}

int32_t llm_ladder(struct llm * m, const char * depths, int32_t rounds,
                   double budget) {
    const bool listed = depths != NULL && depths[0] != 0;
    const char * list = listed ? depths : NULL;
    int32_t * deep = malloc((size_t)m->capacity * sizeof(int32_t));
    float * logits = calloc((size_t)m->vocab, sizeof(float));
    int32_t prompt[READ];
    int32_t depth = listed ? atoi(list) : 0;
    double slowest = 0.0;
    synthetic(prompt, READ, 1000, 37);
    if (deep != NULL) {
        synthetic(deep, m->capacity, 2000, 53);
    }
    printf("bonsai capacity %d threads %d %s %s\n", m->capacity,
           m->pool.count, __VERSION__, BONSAI_FLAGS);
    while (deep != NULL && logits != NULL && depth >= 0 &&
           depth <= m->capacity - READ - WRITE && slowest <= budget) {
        slowest = rung(m, deep, depth, prompt, logits, rounds);
        list = list != NULL ? strchr(list, ',') : NULL;
        depth = list != NULL ? atoi(++list) : listed ? -1 :
                depth == 0 ? READ :
                depth <= INT32_MAX / 2 ? depth * 2 : INT32_MAX;
    }
    if (depth >= 0 && depth > m->capacity - READ - WRITE) {
        printf("d%d refused: capacity %d\n", depth, m->capacity);
    } else if (depth >= 0) {
        printf("d%d skipped: a round took %.1f s, budget %.1f s\n", depth,
               slowest, budget);
    }
    fflush(stdout);
    free(deep);
    free(logits);
    return deep != NULL && logits != NULL ? 0 : 1;
}

static const char * const thinkless = "<think>\n\n</think>\n\n";

static void bytes_push(struct bytes * b, const void * data, size_t size) {
    size_t grown = b->capacity == 0 ? 4096 : b->capacity;
    while (grown < b->length + size + 1) {
        grown *= 2;
    }
    char * next = grown > b->capacity ? realloc(b->data, grown) : b->data;
    if (next != NULL) {
        b->data = next;
        b->capacity = grown;
        memcpy(b->data + b->length, data, size);
        b->length += size;
        b->data[b->length] = 0;
    }
}

static void bytes_add(struct bytes * b, const char * text) {
    bytes_push(b, text, strlen(text));
}

static size_t utf8_whole(const char * p, size_t length) {
    size_t back = 0;
    while (back < 3 && back < length &&
           ((uint8_t)p[length - 1 - back] & 0xC0) == 0x80) {
        back++;
    }
    const uint8_t lead = length > back ? (uint8_t)p[length - 1 - back] : 0;
    const size_t need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 :
                        lead >= 0xC0 ? 2 : 1;
    return need > back + 1 ? length - back - 1 : length;
}

static void chat_render(struct bytes * out, const char * const * roles,
                        const char * const * contents, int32_t count,
                        bool think) {
    for (int32_t i = 0; i < count; i++) {
        bytes_add(out, "<|im_start|>");
        bytes_add(out, roles[i]);
        bytes_add(out, "\n");
        if (strcmp(roles[i], "assistant") == 0) {
            bytes_add(out, strstr(contents[i], "</think>") != NULL ?
                           "<think>\n" : thinkless);
        }
        bytes_add(out, contents[i]);
        bytes_add(out, "<|im_end|>\n");
    }
    bytes_add(out, "<|im_start|>assistant\n");
    bytes_add(out, think ? "<think>\n" : thinkless);
}

static bool user_at(const struct bytes * b, size_t at) {
    static const char tag[] = "<|im_start|>user\n";
    return b->length - at >= sizeof tag - 1 &&
           memcmp(b->data + at, tag, sizeof tag - 1) == 0;
}

static size_t user_next(const struct bytes * b, size_t from) {
    size_t at = from;
    while (at < b->length && !user_at(b, at)) {
        at++;
    }
    return at;
}

static int32_t part_count(struct llm * m, const struct bytes * b, size_t from,
                          size_t to) {
    char * part = malloc(to - from + 1);
    int32_t count = INT32_MAX;
    if (part != NULL) {
        memcpy(part, b->data + from, to - from);
        part[to - from] = 0;
        count = llm_encode(m, part, m->ids, m->capacity);
    }
    free(part);
    return count;
}

static int32_t mark_pick(const int32_t * marks, int32_t count, int64_t used,
                         int64_t goal) {
    int32_t i = 0;
    while (i + 1 < count && used - ((int64_t)marks[i] - marks[0]) > goal) {
        i++;
    }
    return i;
}

static void marks_drop(struct llm * m, int32_t first, int32_t cut) {
    const int32_t count = m->marked - first;
    for (int32_t i = 0; i < count; i++) {
        const int32_t mark = m->marks[first + i];
        m->marks[i] = mark > cut ? mark - cut : 0;
    }
    m->marked = count;
}

static void rows_cut(struct llm * m, int32_t a, int32_t b) {
    const size_t row = (size_t)m->kv * sizeof(_Float16);
    const size_t moved = (size_t)(m->position - b) * row;
    for (int32_t l = 0; l < m->layers; l++) {
        if (!recurrent(m, l)) {
            struct layer * y = &m->layer[l];
            memmove(y->keys + (size_t)a * m->kv, y->keys + (size_t)b * m->kv,
                    moved);
            memmove(y->values + (size_t)a * m->kv,
                    y->values + (size_t)b * m->kv, moved);
        }
    }
    m->position -= b - a;
    m->gap += b - a;
}

static void room_make(struct llm * m, int32_t need) {
    const int64_t used = (int64_t)m->position + need;
    if (used > m->capacity && m->marked > 0 && m->marked <= MARKS &&
        m->gap >= 0 && used + m->gap <= m->context) {
        const int32_t pick = mark_pick(m->marks, m->marked, used,
                                       m->capacity / 2);
        const int32_t a = m->marks[0];
        const int32_t b = m->marks[pick];
        if (0 <= a && a < b && b <= m->position &&
            used - (b - a) <= m->capacity) {
            rows_cut(m, a, b);
            marks_drop(m, pick, b - a);
        }
    }
}

static void marks_note(struct llm * m, const struct bytes * b, size_t from) {
    size_t at = user_next(b, from);
    int64_t row = (int64_t)m->position - part_count(m, b, at, b->length);
    while (at < b->length) {
        const size_t next = user_next(b, at + 1);
        if (0 <= row && row <= INT32_MAX && m->marked < MARKS) {
            m->marks[m->marked] = (int32_t)row;
            m->marked++;
        }
        row += part_count(m, b, at, next);
        at = next;
    }
}

static bool room_feed(struct llm * m, const int32_t * ids, int32_t count,
                      int32_t spare, float * logits) {
    if (count > 0) {
        room_make(m, count + spare);
    }
    return room_for(m, count + spare) && llm_feed(m, ids, count, logits);
}

static bool text_feed(struct llm * m, const char * text, int32_t spare,
                      float * logits) {
    const int32_t count = llm_encode(m, text, m->ids, m->capacity);
    return count <= m->capacity &&
           room_feed(m, m->ids, count, spare, logits);
}

static const char * const chat_end = "<|im_end|>\n";

static int32_t close_count(struct llm * m) {
    return llm_encode(m, chat_end, m->ids, m->capacity);
}

static bool prompt_extend(struct llm * m, const struct bytes * prompt) {
    const size_t from = m->fed.length;
    const int32_t spare = close_count(m);
    const int32_t marked = m->marked;
    if (user_at(prompt, from) && m->marked < MARKS) {
        m->marks[m->marked] = m->position;
        m->marked++;
    }
    const bool fed = text_feed(m, prompt->data + from, spare, m->logits);
    if (fed) {
        bytes_add(&m->fed, prompt->data + from);
        marks_note(m, prompt, from + 1);
    } else {
        m->marked = marked;
    }
    return fed;
}

static size_t keep_from(struct llm * m, const struct bytes * b,
                        size_t first) {
    int64_t count = part_count(m, b, 0, b->length);
    const int64_t goal = count > m->capacity ? m->capacity / 2 : m->capacity;
    size_t from = first;
    size_t next = user_next(b, first < b->length ? first + 1 : first);
    while (count > goal && next < b->length) {
        count -= part_count(m, b, from, next);
        from = next;
        next = user_next(b, next + 1);
    }
    return from;
}

static int32_t text_fit(struct llm * m, const struct bytes * b, size_t first,
                        size_t from) {
    const int32_t head = part_count(m, b, 0, first);
    const int32_t rest = head <= m->capacity ?
        llm_encode(m, b->data + from, m->ids + head, m->capacity - head) :
        INT32_MAX;
    const int64_t need = (int64_t)head + rest;
    return need > 0 && need <= m->capacity ? (int32_t)need : 0;
}

static bool prompt_reread(struct llm * m, const struct bytes * prompt) {
    const size_t first = user_next(prompt, 0);
    const size_t from = keep_from(m, prompt, first);
    const int32_t count = text_fit(m, prompt, first, from);
    if (count > 0) {
        llm_reset(m);
    }
    const bool fed = count > 0 && llm_feed(m, m->ids, count, m->logits);
    if (fed) {
        bytes_add(&m->fed, prompt->data);
        marks_note(m, prompt, from);
    }
    return fed;
}

static bool chat_feed(struct llm * m, const struct bytes * prompt) {
    const bool kept = m->fed.length == 0 ||
                      (m->fed.length < prompt->length &&
                       memcmp(m->fed.data, prompt->data, m->fed.length) == 0);
    return prompt->length < INT32_MAX &&
           ((kept && prompt_extend(m, prompt)) || prompt_reread(m, prompt));
}

static void chat_close(struct llm * m, const struct bytes * text) {
    if (text_feed(m, chat_end, 0, NULL)) {
        bytes_push(&m->fed, text->data, text->length);
        bytes_add(&m->fed, chat_end);
    } else {
        llm_reset(m);
    }
}

static const char * const out_of_time =
    "\n\nOkay, I am out of time to think. Let me give the final answer "
    "based on what I have worked out so far.\n</think>\n\n";

struct turn {
    struct bytes text;
    size_t sent;
    int32_t * counts;
    int32_t thought;
    int32_t spare;
    bool thinking;
};

static void penalize(struct llm * m, const struct llm_reply * r,
                     const int32_t * counts) {
    const float repeat = r->repetition_penalty > 0.0f ?
                         r->repetition_penalty : 1.0f;
    const bool any = counts != NULL && (r->presence_penalty != 0.0f ||
                     r->frequency_penalty != 0.0f || repeat != 1.0f);
    for (int32_t id = 0; any && id < m->vocab; id++) {
        if (counts[id] > 0) {
            const float logit = m->logits[id];
            m->logits[id] = (logit > 0.0f ? logit / repeat : logit * repeat) -
                            r->presence_penalty -
                            r->frequency_penalty * (float)counts[id];
        }
    }
}

static bool turn_send(const struct llm_reply * r, struct turn * t) {
    const size_t whole = utf8_whole(t->text.data, t->text.length);
    const bool alive = whole == t->sent ||
                       r->sink(r->context, t->text.data + t->sent,
                               (int32_t)(whole - t->sent));
    t->sent = whole;
    return alive;
}

static bool think_close(struct llm * m, const struct llm_reply * r,
                        struct turn * t, const char * close) {
    const bool fed = text_feed(m, close, t->spare, m->logits);
    t->thinking = false;
    if (fed) {
        bytes_add(&t->text, close);
    }
    return fed && turn_send(r, t);
}

static bool think_spent(const struct llm_reply * r, const struct turn * t) {
    const bool line = t->text.length > 0 &&
                      t->text.data[t->text.length - 1] == '\n';
    const bool soft = r->think_soft > 0 && t->thought >= r->think_soft &&
                      line;
    const bool hard = r->think_hard > 0 && t->thought >= r->think_hard;
    return t->thinking && (soft || hard);
}

static bool turn_take(struct llm * m, const struct llm_reply * r,
                      struct turn * t, int32_t token) {
    char piece[PIECE];
    const int32_t size = llm_text(m, token, piece, PIECE);
    bytes_push(&t->text, piece, (size_t)size);
    if (t->counts != NULL) {
        t->counts[token]++;
    }
    t->thinking = t->thinking && strcmp(piece, "</think>") != 0;
    t->thought += t->thinking ? 1 : 0;
    return turn_send(r, t) &&
           (!think_spent(r, t) || think_close(m, r, t, out_of_time));
}

static int32_t turn_next(struct llm * m, const struct llm_reply * r,
                         struct turn * t) {
    penalize(m, r, t->counts);
    const int32_t token = llm_sample(m, m->logits, r->temperature, r->top_p,
                                     r->top_k);
    const bool cut = t->thinking && llm_end(m, token) &&
                     think_close(m, r, t, "</think>\n\n");
    return cut ? turn_next(m, r, t) : token;
}

static int32_t chat_reply(struct llm * m, const struct llm_reply * r) {
    struct turn t = { .counts = calloc((size_t)m->vocab, sizeof(int32_t)),
                      .spare = close_count(m), .thinking = r->think };
    int32_t count = 0;
    bool alive = true;
    bytes_add(&t.text, "");
    int32_t token = turn_next(m, r, &t);
    while (alive && count < r->limit && !llm_end(m, token) &&
           room_feed(m, &token, 1, t.spare, m->logits)) {
        alive = turn_take(m, r, &t, token);
        token = turn_next(m, r, &t);
        count++;
    }
    if (alive && t.text.length > t.sent) {
        r->sink(r->context, t.text.data + t.sent,
                (int32_t)(t.text.length - t.sent));
    }
    chat_close(m, &t.text);
    free(t.counts);
    free(t.text.data);
    return count;
}

int32_t llm_chat(struct llm * m, const char * const * roles,
                 const char * const * contents, int32_t count,
                 const struct llm_reply * reply) {
    int32_t made = -1;
    if (!m->replying) {
        struct bytes prompt = { 0 };
        chat_render(&prompt, roles, contents, count, reply->think);
        m->replying = prompt.data != NULL && chat_feed(m, &prompt);
        made = m->replying ? chat_reply(m, reply) : -1;
        m->replying = false;
        free(prompt.data);
    }
    return made;
}

struct state_head {
    char magic[8];
    uint32_t key;
    int32_t position;
    uint64_t model;
    uint64_t fed;
    uint64_t gap;
};

static void layer_blobs(struct llm * m, int32_t l, int32_t position,
                        void * blob[2], size_t size[2]) {
    struct layer * y = &m->layer[l];
    const bool scan = recurrent(m, l);
    blob[0] = scan ? (void *)y->conv : (void *)y->keys;
    blob[1] = scan ? (void *)y->state : (void *)y->values;
    size[0] = scan ? (size_t)m->conv * (size_t)(m->kernel - 1) *
                     sizeof(float) :
                     (size_t)position * (size_t)m->kv * sizeof(_Float16);
    size[1] = scan ? (size_t)m->vheads * (size_t)m->dstate *
                     (size_t)m->dstate * sizeof(float) : size[0];
}

static uint64_t state_bytes(struct llm * m, int32_t position,
                            uint64_t fed) {
    uint64_t total = sizeof(struct state_head) + fed;
    for (int32_t l = 0; l < m->layers; l++) {
        void * blob[2];
        size_t size[2];
        layer_blobs(m, l, position, blob, size);
        total += size[0] + size[1];
    }
    return total;
}

static bool state_io(struct llm * m, FILE * file, int32_t position,
                     bool saving) {
    size_t wanted = 0;
    size_t moved = 0;
    for (int32_t l = 0; l < m->layers; l++) {
        void * blob[2];
        size_t size[2];
        layer_blobs(m, l, position, blob, size);
        for (int32_t k = 0; k < 2; k++) {
            wanted += size[k];
            moved += saving ? fwrite(blob[k], 1, size[k], file) :
                              fread(blob[k], 1, size[k], file);
        }
    }
    return moved == wanted;
}

static struct state_head state_head_of(const struct llm * m,
                                       const char * key) {
    struct state_head h = { .magic = "bonsai2",
                            .key = hash((const uint8_t *)key,
                                        (int32_t)strlen(key)),
                            .position = m->position, .model = m->size,
                            .fed = m->fed.length,
                            .gap = (uint64_t)m->gap };
    return h;
}

bool llm_state_save(struct llm * m, const char * path, const char * key) {
    const struct state_head head = state_head_of(m, key);
    FILE * file = fopen(path, "wb");
    const bool written = file != NULL &&
        fwrite(&head, sizeof head, 1, file) == 1 &&
        (head.fed == 0 ||
         fwrite(m->fed.data, 1, head.fed, file) == head.fed) &&
        state_io(m, file, head.position, true);
    const bool closed = file != NULL && fclose(file) == 0;
    if (file != NULL && !(written && closed)) {
        remove(path);
    }
    return written && closed;
}

static bool state_fits(struct llm * m, const struct state_head * h,
                       const char * key, FILE * file) {
    const struct state_head want = state_head_of(m, key);
    struct stat info = { 0 };
    return fstat(fileno(file), &info) == 0 &&
           memcmp(h->magic, want.magic, sizeof h->magic) == 0 &&
           h->key == want.key && h->model == want.model &&
           h->position >= 0 && h->position <= m->capacity &&
           h->position <= m->context &&
           h->gap <= (uint64_t)(m->context - h->position) &&
           h->fed < (uint64_t)info.st_size &&
           state_bytes(m, h->position, h->fed) == (uint64_t)info.st_size;
}

static bool state_read(struct llm * m, FILE * file,
                       const struct state_head * h) {
    char * text = malloc((size_t)h->fed + 1);
    llm_reset(m);
    const bool read = text != NULL &&
                      fread(text, 1, (size_t)h->fed, file) == h->fed &&
                      state_io(m, file, h->position, false);
    if (read) {
        bytes_push(&m->fed, text, (size_t)h->fed);
        m->position = h->position;
        m->gap = (int32_t)h->gap;
    } else {
        llm_reset(m);
    }
    free(text);
    return read;
}

bool llm_state_load(struct llm * m, const char * path, const char * key) {
    struct state_head head = { 0 };
    FILE * file = fopen(path, "rb");
    const bool loaded = file != NULL &&
                        fread(&head, sizeof head, 1, file) == 1 &&
                        state_fits(m, &head, key, file) &&
                        state_read(m, file, &head);
    if (file != NULL) {
        fclose(file);
    }
    return loaded;
}

#ifndef NO_MAIN

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>

enum { HEAD_LIMIT = 16384, BODY_LIMIT = 64 << 20, REPLY = 2048 };

static const char * const events =
    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
    "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";

struct request {
    char method[16];
    char path[256];
    struct bytes body;
};

struct server {
    struct llm * m;
    struct bytes page;
};

struct client {
    int fd;
    bool stream;
    struct bytes text;
};

static bool send_all(int fd, const void * data, size_t size) {
    size_t sent = 0;
    ssize_t n = 1;
    while (sent < size && n > 0) {
        n = send(fd, (const char *)data + sent, size - sent, 0);
        sent += n > 0 ? (size_t)n : 0;
    }
    return sent == size;
}

static bool body_send(int fd, int status, const char * type,
                      const char * body, size_t length) {
    char head[256];
    const int size = snprintf(head, sizeof head,
                              "HTTP/1.1 %d %s\r\nContent-Type: %s\r\n"
                              "Content-Length: %zu\r\n"
                              "Connection: close\r\n\r\n", status,
                              status == 200 ? "OK" : "Error", type, length);
    return size > 0 && send_all(fd, head, (size_t)size) &&
           send_all(fd, body, length);
}

static int error_send(int fd, int status, const char * message) {
    char json[256];
    const int size = snprintf(json, sizeof json,
                              "{\"error\":{\"message\":\"%s\"}}", message);
    body_send(fd, status, "application/json", json, (size_t)size);
    return status;
}

static const char * json_close(const char * begin, const char * end) {
    const char * close = begin;
    while (close < end && *close != '"') {
        close += *close == '\\' ? 2 : 1;
    }
    return close < end ? close : NULL;
}

static const char * json_skip(const char * value, const char * end) {
    const char * at = value;
    int32_t depth = 0;
    do {
        const char * close = at < end && *at == '"' ?
                             json_close(at + 1, end) : NULL;
        if (at < end && *at == '"') {
            at = close != NULL ? close + 1 : end;
        } else if (at < end) {
            depth += *at == '{' || *at == '[' ? 1 :
                     *at == '}' || *at == ']' ? -1 : 0;
            at++;
        }
    } while (at < end && (depth > 0 ||
             (depth == 0 && strchr(",}] \t\r\n", *at) == NULL)));
    return at;
}

static const char * json_after(const char * close, const char * end) {
    const char * colon = close != NULL ?
                         close + 1 + strspn(close + 1, " \t\r\n") : end;
    const char * value = colon < end && *colon == ':' ?
                         colon + 1 + strspn(colon + 1, " \t\r\n") : end;
    return value < end ? value : NULL;
}

static const char * json_member(const char * object, const char * end,
                                const char * key) {
    const size_t n = strlen(key);
    const char * at = object != NULL && object < end && *object == '{' ?
                      object + 1 + strspn(object + 1, " \t\r\n") : end;
    const char * found = NULL;
    while (found == NULL && at < end && *at == '"') {
        const char * close = json_close(at + 1, end);
        const char * value = json_after(close, end);
        if (value != NULL && (size_t)(close - at - 1) == n &&
            memcmp(at + 1, key, n) == 0) {
            found = value;
        }
        at = value != NULL ? json_skip(value, end) : end;
        at += at < end ? strspn(at, " \t\r\n,") : 0;
    }
    return found;
}

static uint32_t hex4(const char * p) {
    uint32_t value = 0;
    for (int32_t i = 0; i < 4; i++) {
        const char c = p[i];
        value = value * 16 + (uint32_t)(c <= '9' ? c - '0' :
                                        (c | 32) - 'a' + 10);
    }
    return value;
}

static size_t utf8_put(char * out, uint32_t c) {
    const size_t size = c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4;
    const uint8_t lead[5] = { 0, 0, 0xC0, 0xE0, 0xF0 };
    for (size_t i = size - 1; i > 0; i--) {
        out[i] = (char)(0x80 | (c & 63));
        c >>= 6;
    }
    out[0] = (char)(lead[size] | c);
    return size;
}

static void json_text(struct bytes * out, const char * p, const char * end) {
    while (p < end) {
        const bool escaped = *p == '\\' && p + 1 < end;
        const char c = escaped ? p[1] : *p;
        const bool hex = escaped && c == 'u' && p + 6 <= end;
        const uint32_t high = hex ? hex4(p + 2) : 0;
        const bool pair = hex && high >= 0xD800 && high < 0xDC00 &&
                          p + 12 <= end && p[6] == '\\' && p[7] == 'u';
        const uint32_t code = pair ?
            0x10000 + ((high - 0xD800) << 10) + (hex4(p + 8) - 0xDC00) : high;
        char piece[4];
        piece[0] = !escaped ? c : c == 'n' ? '\n' : c == 't' ? '\t' :
                   c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c;
        bytes_push(out, piece, hex ? utf8_put(piece, code) : 1);
        p += pair ? 12 : hex ? 6 : escaped ? 2 : 1;
    }
}

static void json_escape(struct bytes * out, const char * text,
                        size_t length) {
    for (size_t i = 0; i < length; i++) {
        const uint8_t c = (uint8_t)text[i];
        const char * named = c == '"' ? "\\\"" : c == '\\' ? "\\\\" :
                             c == '\n' ? "\\n" : c == '\r' ? "\\r" :
                             c == '\t' ? "\\t" : NULL;
        char piece[8] = { (char)c, 0 };
        if (named != NULL) {
            memcpy(piece, named, 3);
        } else if (c < 0x20) {
            snprintf(piece, sizeof piece, "\\u%04x", c);
        }
        bytes_push(out, piece, c >= 0x20 && named == NULL ? 1 :
                   strlen(piece));
    }
}

static float json_number(const char * body, const char * end,
                         const char * key, float fallback) {
    const char * value = json_member(body, end, key);
    const bool numeric = value != NULL && *value != 0 &&
                         strchr("-.0123456789", *value) != NULL;
    const float read = numeric ? strtof(value, NULL) : fallback;
    return isfinite(read) ? read : fallback;
}

static int32_t json_int(const char * body, const char * end,
                        const char * key, int32_t fallback) {
    const float read = json_number(body, end, key, (float)fallback);
    return read >= -2147483648.0f && read < 2147483648.0f ? (int32_t)read :
           fallback;
}

static bool json_true(const char * body, const char * end, const char * key) {
    const char * value = json_member(body, end, key);
    return value != NULL && *value == 't';
}

static const char * messages_start(const char * body, const char * end) {
    const char * list = json_member(body, end, "messages");
    const char * at = list != NULL && *list == '[' ? list + 1 : end;
    return at + (at < end ? strspn(at, " \t\r\n") : 0);
}

static const char * message_next(const char * at, const char * end) {
    const char * close = json_skip(at, end);
    return close + (close < end ? strspn(close, " \t\r\n,") : 0);
}

static void field_text(struct bytes * out, const char * object,
                       const char * end, const char * key) {
    const char * value = json_member(object, end, key);
    const char * close = value != NULL && *value == '"' ?
                         json_close(value + 1, end) : NULL;
    bytes_add(out, "");
    if (close != NULL) {
        json_text(out, value + 1, close);
    }
}

static bool event_send(int fd, const char * text, size_t length,
                       const char * reason) {
    struct bytes e = { 0 };
    bytes_add(&e, "data: {\"object\":\"chat.completion.chunk\","
                  "\"choices\":[{\"index\":0,\"delta\":{");
    if (reason == NULL) {
        bytes_add(&e, "\"content\":\"");
        json_escape(&e, text, length);
        bytes_add(&e, "\"}}]}\n\n");
    } else {
        bytes_add(&e, "},\"finish_reason\":\"");
        bytes_add(&e, reason);
        bytes_add(&e, "\"}]}\n\ndata: [DONE]\n\n");
    }
    const bool sent = send_all(fd, e.data, e.length);
    free(e.data);
    return sent;
}

static bool answer_send(int fd, const struct bytes * text,
                        const char * reason) {
    struct bytes e = { 0 };
    bytes_add(&e, "{\"object\":\"chat.completion\",\"model\":\"bonsai\","
                  "\"choices\":[{\"index\":0,\"message\":{\"role\":"
                  "\"assistant\",\"content\":\"");
    json_escape(&e, text->data, text->length);
    bytes_add(&e, "\"},\"finish_reason\":\"");
    bytes_add(&e, reason);
    bytes_add(&e, "\"}]}");
    const bool sent = body_send(fd, 200, "application/json", e.data,
                                e.length);
    free(e.data);
    return sent;
}

static bool client_sink(void * context, const char * text, int32_t length) {
    struct client * c = context;
    bytes_push(&c->text, text, (size_t)length);
    return !c->stream || event_send(c->fd, text, (size_t)length, NULL);
}

static int chat_answer(struct client * c, int32_t made, int32_t limit) {
    const char * reason = made < limit ? "stop" : "length";
    const char * full = "data: {\"error\":{\"message\":\"context full\"}}"
                        "\n\ndata: [DONE]\n\n";
    int status = 200;
    if (made < 0 && c->stream) {
        send_all(c->fd, full, strlen(full));
    } else if (made < 0) {
        status = error_send(c->fd, 400, "context full or empty");
    } else if (c->stream) {
        status = event_send(c->fd, NULL, 0, reason) ? 200 : 500;
    } else {
        status = answer_send(c->fd, &c->text, reason) ? 200 : 500;
    }
    return status;
}

static int32_t messages_read(struct bytes * fields, const char * body,
                             const char * end, int32_t count) {
    int32_t read = 0;
    for (const char * at = messages_start(body, end);
         read < count && at < end && *at == '{'; at = message_next(at, end)) {
        const char * close = json_skip(at, end);
        field_text(&fields[read], at, close, "role");
        field_text(&fields[count + read], at, close, "content");
        read++;
    }
    return read;
}

static bool zero_inside(const struct bytes * fields, int32_t count) {
    int32_t i = 0;
    while (i < count && strlen(fields[i].data) == fields[i].length) {
        i++;
    }
    return i < count;
}

static int chat(struct server * s, int fd, const struct request * r) {
    const char * body = r->body.data != NULL ? r->body.data : "";
    const char * end = body + r->body.length;
    struct client c = { .fd = fd,
                        .stream = json_true(body, end, "stream") };
    const struct llm_reply reply = {
        .temperature = json_number(body, end, "temperature", 0.7f),
        .top_p = json_number(body, end, "top_p", 0.8f),
        .top_k = json_int(body, end, "top_k", 0),
        .presence_penalty = json_number(body, end, "presence_penalty", 0.0f),
        .frequency_penalty =
            json_number(body, end, "frequency_penalty", 0.0f),
        .repetition_penalty =
            json_number(body, end, "repetition_penalty", 1.0f),
        .think = json_true(body, end, "think"),
        .think_soft = json_int(body, end, "think_soft", 0),
        .think_hard = json_int(body, end, "think_hard", 0),
        .limit = json_int(body, end, "max_tokens", REPLY),
        .sink = client_sink, .context = &c
    };
    int32_t count = 0;
    for (const char * at = messages_start(body, end); at < end && *at == '{';
         at = message_next(at, end)) {
        count++;
    }
    struct bytes * fields = calloc((size_t)count * 2 + 1,
                                   sizeof(struct bytes));
    const char ** texts = calloc((size_t)count * 2 + 1, sizeof(char *));
    const bool made = fields != NULL && texts != NULL &&
                      messages_read(fields, body, end, count) == count;
    for (int32_t i = 0; made && i < 2 * count; i++) {
        texts[i] = fields[i].data;
    }
    const bool zero = made && zero_inside(fields, 2 * count);
    const bool opened = made && !zero &&
                        (!c.stream || send_all(fd, events, strlen(events)));
    const int status = zero ?
        error_send(fd, 400, "a message holds a zero character") :
        chat_answer(&c, opened ?
            llm_chat(s->m, texts, texts + count, count, &reply) : -1,
            reply.limit);
    for (int32_t i = 0; fields != NULL && i < 2 * count; i++) {
        free(fields[i].data);
    }
    free(fields);
    free(texts);
    free(c.text.data);
    return status;
}

static int models(int fd) {
    const char * json = "{\"object\":\"list\",\"data\":[{\"id\":\"bonsai\","
                        "\"object\":\"model\"}]}";
    return body_send(fd, 200, "application/json", json, strlen(json)) ?
           200 : 500;
}

static int route(struct server * s, int fd, const struct request * r) {
    const bool get = strcmp(r->method, "GET") == 0;
    const bool post = strcmp(r->method, "POST") == 0;
    int status = 404;
    if (get && strcmp(r->path, "/") == 0 && s->page.length > 0) {
        status = body_send(fd, 200, "text/html; charset=utf-8",
                           s->page.data, s->page.length) ? 200 : 500;
    } else if (get && strcmp(r->path, "/v1/models") == 0) {
        status = models(fd);
    } else if (post && strcmp(r->path, "/v1/chat/completions") == 0) {
        status = chat(s, fd, r);
    } else {
        status = error_send(fd, 404, "not found");
    }
    return status;
}

static long head_read(int fd, struct bytes * head) {
    long end = -1;
    ssize_t n = 1;
    while (end < 0 && n > 0 && head->length < HEAD_LIMIT) {
        const char * mark = head->length > 0 ?
            memmem(head->data, head->length, "\r\n\r\n", 4) : NULL;
        char part[1024];
        if (mark != NULL) {
            end = (long)(mark - head->data) + 4;
        } else {
            n = read(fd, part, sizeof part);
            bytes_push(head, part, n > 0 ? (size_t)n : 0);
        }
    }
    return end;
}

static bool request_read(int fd, struct request * r) {
    struct bytes head = { 0 };
    const long end = head_read(fd, &head);
    const char * declared = end >= 0 ?
                            strcasestr(head.data, "content-length:") : NULL;
    const size_t length = declared != NULL ?
                          strtoul(declared + 15, NULL, 10) : 0;
    const size_t have = end >= 0 ? head.length - (size_t)end : 0;
    const bool parsed = end >= 0 && length <= BODY_LIMIT && have <= length &&
                        sscanf(head.data, "%15s %255s", r->method,
                               r->path) == 2;
    ssize_t n = 1;
    if (parsed) {
        bytes_push(&r->body, head.data + end, have);
    }
    while (parsed && r->body.length < length && n > 0) {
        char part[16384];
        const size_t left = length - r->body.length;
        n = read(fd, part, left < sizeof part ? left : sizeof part);
        bytes_push(&r->body, part, n > 0 ? (size_t)n : 0);
    }
    free(head.data);
    return parsed && r->body.length == length;
}

static void serve_one(struct server * s, int fd) {
    struct request r = { 0 };
    const int status = request_read(fd, &r) ? route(s, fd, &r) :
                       error_send(fd, 400, "bad request");
    say("%s %s -> %d", r.method, r.path, status);
    free(r.body.data);
}

static int serve(struct server * s, int port) {
    const int listener = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in address = {
        .sin_family = AF_INET, .sin_port = htons((uint16_t)port),
        .sin_addr.s_addr = htonl(INADDR_LOOPBACK)
    };
    const int reuse = 1;
    signal(SIGPIPE, SIG_IGN);
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof reuse);
    const bool bound = listener >= 0 &&
        bind(listener, (struct sockaddr *)&address, sizeof address) == 0 &&
        listen(listener, 16) == 0;
    say(bound ? "bonsai: http://127.0.0.1:%d" : "bonsai: cannot bind %d",
        port);
    while (bound) {
        const int fd = accept(listener, NULL, NULL);
        if (fd >= 0) {
            serve_one(s, fd);
            close(fd);
        }
    }
    return 1;
}

static void page_load(struct bytes * page, const char * path) {
    FILE * file = fopen(path, "rb");
    char part[4096];
    size_t n = file != NULL ? 1 : 0;
    while (n > 0) {
        n = fread(part, 1, sizeof part, file);
        bytes_push(page, part, n);
    }
    if (file != NULL) {
        fclose(file);
    } else {
        say("bonsai: no page %s", path);
    }
}

static int32_t arg_at(int argc, const char * argv[], const char * key) {
    int32_t at = 0;
    for (int32_t i = 2; i < argc; i++) {
        at = strcmp(argv[i], key) == 0 ? i : at;
    }
    return at;
}

static const char * option(int argc, const char * argv[], const char * key,
                           const char * fallback) {
    const int32_t at = arg_at(argc, argv, key);
    return at > 0 && at + 1 < argc ? argv[at + 1] : fallback;
}

static int server_run(struct llm * m, int argc, const char * argv[]) {
    struct server s = { .m = m };
    page_load(&s.page, option(argc, argv, "--page", "index.html"));
    const int status = serve(&s, atoi(option(argc, argv, "--port", "8080")));
    free(s.page.data);
    return status;
}

int main(int argc, const char * argv[]) {
    const char * context = option(argc, argv, "--context", "0");
    const char * threads = option(argc, argv, "--threads", "0");
    struct llm * m = argc > 1 ?
                     llm_open(argv[1], atoi(context), atoi(threads)) : NULL;
    int status = 1;
    if (m == NULL) {
        say("usage: bonsai model.gguf [--context n] [--threads n] "
            "[--port n] [--page index.html]\n"
            "       bonsai model.gguf --ladder [--depth a,b,...] "
            "[--rounds n] [--budget seconds]");
    } else if (arg_at(argc, argv, "--ladder") > 0) {
        status = llm_ladder(m, option(argc, argv, "--depth", NULL),
                            atoi(option(argc, argv, "--rounds", "1")),
                            atof(option(argc, argv, "--budget", "600")));
    } else {
        status = server_run(m, argc, argv);
    }
    llm_close(m);
    return status;
}

#endif
