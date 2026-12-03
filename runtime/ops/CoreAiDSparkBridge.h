#pragma once

// The C ABI of the DSpark backbone transport inside
// librichengine_coreai.dylib (ops/CoreAiDSparkShim.swift). The bridge owns
// every CoreAI and Swift type; callers pass only MTLBuffer handles, byte
// offsets, geometry and shared-event values.
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *coreai_dspark_ref;

typedef struct {
  void *buffer;
  uint64_t offset;
} coreai_dspark_buf;

// All tensors are fp16 and have the fixed shapes validated at open:
// embedded/final_hidden [lanes,query_rows,hidden], rope_cos/sin
// [lanes,query_rows,head_dimension/2], context_mask [lanes,ring_modulus],
// block_mask [lanes,1,query_rows,query_rows], context_keys
// [layers,lanes,kv_heads,ring_modulus,head_dimension], context_values
// [layers,lanes,kv_heads,head_dimension,ring_modulus].
typedef struct {
  coreai_dspark_buf embedded;
  coreai_dspark_buf rope_cos;
  coreai_dspark_buf rope_sin;
  coreai_dspark_buf context_mask;
  coreai_dspark_buf block_mask;
  coreai_dspark_buf context_keys;
  coreai_dspark_buf context_values;
  coreai_dspark_buf final_hidden;
  uint64_t wait;
  uint64_t signal;
} coreai_dspark_job;

coreai_dspark_ref coreai_dspark_open(
    const char *path, const char *name, void *device, void *event,
    uint64_t lanes, uint64_t query_rows, uint64_t hidden, uint64_t layers,
    uint64_t kv_heads, uint64_t head_dimension, uint64_t ring_modulus,
    const char **error);

int coreai_dspark_start(coreai_dspark_ref ref, const coreai_dspark_job *job,
                        void (*report)(void *ctx, int ok), void *ctx);

void coreai_dspark_close(coreai_dspark_ref ref);

#ifdef __cplusplus
}
#endif
