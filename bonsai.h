#ifndef BONSAI_H
#define BONSAI_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct llm;

struct llm_reply {
    float   temperature;
    float   top_p;
    int32_t limit;
    bool    (* sink)(void * context, const char * text, int32_t length);
    void *  context;
};

struct llm * llm_open(const char * path, int32_t context, int32_t threads);
void         llm_close(struct llm * m);
int32_t      llm_vocab(const struct llm * m);
int32_t      llm_position(const struct llm * m);
int32_t      llm_capacity(const struct llm * m);
int32_t      llm_threads(const struct llm * m);
void         llm_reset(struct llm * m);
bool         llm_feed(struct llm * m, const int32_t * ids, int32_t count,
                      float * logits);
int32_t      llm_encode(const struct llm * m, const char * text,
                        int32_t * ids, int32_t capacity);
int32_t      llm_text(const struct llm * m, int32_t id, char * text,
                      int32_t capacity);
bool         llm_end(const struct llm * m, int32_t id);
int32_t      llm_sample(struct llm * m, const float * logits,
                        float temperature, float top_p);
int32_t      llm_chat(struct llm * m, const char * const * roles,
                      const char * const * contents, int32_t count,
                      const struct llm_reply * reply);
int32_t      llm_ladder(struct llm * m, const char * depths, int32_t rounds,
                        double budget);

#ifdef __cplusplus
}
#endif

#endif
