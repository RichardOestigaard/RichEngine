#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/q4_mpp_tiles.h"

// The MPP matmul's M must be a multiple of 8, so a partial affine decode
// tile still runs the eight-row tile; the gather stages only its live rows
// and q4_mpp_tile_live stores only those rows. grouped_routes keeps ~0u
// padding for the skipped rows, so combine indexing is unchanged.
inline uint moe_gather_rows(uint rows) {
  return min(rows, 8u);
}

// Routes group rows by expert so each tile streams its weights once. Each row
// carries top_k routed experts plus the shared expert (id `experts`), weighted
// by the sigmoid of its scalar gate. Experts use the packed Q4 layout
// (kQ4StorageColumns-column tiles).
//
// Routing first writes 256 fp32 scores per row, then sorts them. Q8 affine
// terms accumulate per K slice, and slices sum in fixed order so both score
// tile shapes produce identical results. The 8-row tile favors short chunks;
// the 32-row tile amortizes weight loads over longer chunks. Measurements
// cover Apple10; Apple9 validation remains outstanding.
constant constexpr uint kMoeRouteSlices = 8;

// Quant groups [x, y) of one K slice; both tiles use this partition.
inline uint2 moe_route_slice(uint slice, uint quant_groups) {
  return uint2(slice * quant_groups / kMoeRouteSlices,
               (slice + 1) * quant_groups / kMoeRouteSlices);
}

// Sum of a staged 64-wide row in a fixed lane order.
inline float moe_route_row_sum(threadgroup const bfloat *row, uint simd_lane) {
  return simd_sum(float(row[simd_lane]) + float(row[simd_lane + 32]));
}

// One quant group's affine term. The explicit fma pins the rounding so both
// tiles evaluate it identically.
inline float moe_route_group_term(float dot, float scale, float sum,
                                  float bias) {
  return fma(dot, scale, sum * bias);
}

// Eight rows by 32 experts per threadgroup. Simdgroup s owns K slice s and
// stages its rows in threadgroup memory, so a ragged tail never reads past
// the last live row; the threadgroup then sums the slice partials in order.
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_route_scores_q8_m8(
    device bfloat *input [[buffer(0)]],
    device uint8_t *router_weights [[buffer(1)]],
    device bfloat *router_scales [[buffer(2)]],
    device bfloat *router_biases [[buffer(3)]],
    device float *scores [[buffer(4)]],
    device uint8_t *shared_weights [[buffer(5)]],
    device bfloat *shared_scales [[buffer(6)]],
    device bfloat *shared_biases [[buffer(7)]],
    constant MoeRouteParams &params [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = 8;
  constexpr uint TileN = 32;
  constexpr uint StorageN = 256;
  constexpr uint Simdgroups = 8;
  static_assert(Simdgroups == kMoeRouteSlices, "one simdgroup per K slice");
  threadgroup uint4 staged_storage[Simdgroups * Rows * 64 * 2 / 16];
  threadgroup float partials[Simdgroups * Rows * TileN];
  threadgroup float parameters[Simdgroups * 2 * TileN];
  threadgroup float sums[Simdgroups * Rows];
  threadgroup float shared_partials[Simdgroups * Rows];
  const uint row_base = group.x * Rows;
  if (row_base >= params.rows)
    return;
  const uint live_rows = min(Rows, params.rows - row_base);
  const uint expert_origin = group.y * TileN;
  const uint quant_groups = params.input_size / 64;

  threadgroup bfloat *staged =
      reinterpret_cast<threadgroup bfloat *>(staged_storage) +
      simd_group * Rows * 64;
  threadgroup float *slice_parameters = parameters + simd_group * 2 * TileN;
  threadgroup float *slice_sums = sums + simd_group * Rows;
  auto a = tensor(staged, dextents<int, 2>{64, int(Rows)},
                  array<int, 2>{1, 64});
  constexpr auto descriptor =
      matmul2d_descriptor(Rows, TileN, 64, false, true, false);
  matmul2d<descriptor, execution_simdgroups<1>> operation;
  auto a_slice = a.slice<64, Rows>(0, 0);
  tensor<device uint8_t, dextents<int, 2>, tensor_inline> first_b(
      router_weights + ulong(expert_origin) * 64, dextents<int, 2>{64, TileN},
      array<int, 2>{1, 64});
  auto first_b_slice = first_b.slice<64, TileN>(0, 0);
  auto partial = operation.get_destination_cooperative_tensor<
      decltype(a_slice), decltype(first_b_slice), float>();
  auto accumulated = operation.get_destination_cooperative_tensor<
      decltype(a_slice), decltype(first_b_slice), float>();
  const bool fullyOccupied =
      uint(accumulated.get_capacity()) * 32u == Rows * TileN;
  const auto traversal =
      fullyOccupied ? Q4Traversal::All : q4_traversal(accumulated);
  q4_visit(accumulated, traversal, [&](ushort i) { accumulated[i] = 0.0f; });

  const uint2 slice = moe_route_slice(simd_group, quant_groups);
  // The shared-expert gate is one more column of the same affine row: the
  // first column tile folds it into the scores row, per quant group, from
  // the staged input and the slice sums it already computed — the select
  // reads the finished logit rather than re-dotting the input.
  const bool fold_shared = params.shared == 1 && expert_origin == 0;
  float gate_acc[Rows] = {};
  const uint stage_row = simd_lane / 4;
  const uint stage_column = (simd_lane % 4) * 16;
  device const bfloat *stage_source =
      input +
      ulong(row_base + min(stage_row, live_rows - 1)) * params.input_size +
      stage_column;
  threadgroup uint4 *stage_destination = reinterpret_cast<threadgroup uint4 *>(
      staged + stage_row * 64 + stage_column);
  for (uint quant_group = slice.x; quant_group < slice.y; ++quant_group) {
    if (stage_row < live_rows) {
      device const uint4 *source = reinterpret_cast<device const uint4 *>(
          stage_source + quant_group * 64);
      stage_destination[0] = source[0];
      stage_destination[1] = source[1];
    } else {
      stage_destination[0] = uint4(0);
      stage_destination[1] = uint4(0);
    }
    const ulong parameter =
        ulong(quant_group) * StorageN + expert_origin + simd_lane;
    slice_parameters[simd_lane] = float(router_scales[parameter]);
    slice_parameters[TileN + simd_lane] = float(router_biases[parameter]);
    simdgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel,
                      thread_scope_simdgroup);
    for (uint row = 0; row < Rows; ++row) {
      const float sum = moe_route_row_sum(staged + row * 64, simd_lane);
      if (simd_lane == 0)
        slice_sums[row] = sum;
    }
    tensor<device uint8_t, dextents<int, 2>, tensor_inline> b(
        router_weights + (ulong(quant_group) * StorageN + expert_origin) * 64,
        dextents<int, 2>{64, TileN}, array<int, 2>{1, 64});
    auto b_slice = b.slice<64, TileN>(0, 0);
    operation.run(a_slice, b_slice, partial);
    simdgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel,
                      thread_scope_simdgroup);
    q4_visit(accumulated, traversal,
             [&](ushort i) __attribute__((always_inline)) {
      auto index = accumulated.get_multidimensional_index(i);
      accumulated[i] = accumulated[i] +
          moe_route_group_term(partial[i], slice_parameters[index[0]],
                               slice_sums[index[1]],
                               slice_parameters[TileN + index[0]]);
    });
    if (fold_shared) {
      // The gate's group term, in the same association as the score
      // columns': x·w_int dots the staged row, then scale and row-sum-bias.
      device const uint8_t *gate =
          shared_weights + ulong(quant_group) * StorageN * 64;
      const float gate_scale =
          float(shared_scales[ulong(quant_group) * StorageN]);
      const float gate_bias =
          float(shared_biases[ulong(quant_group) * StorageN]);
      for (uint row = 0; row < Rows; ++row)
        gate_acc[row] += moe_route_group_term(
            simd_sum(float(staged[row * 64 + simd_lane]) *
                         float(gate[simd_lane]) +
                     float(staged[row * 64 + simd_lane + 32]) *
                         float(gate[simd_lane + 32])),
            gate_scale, slice_sums[row], gate_bias);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel,
                      thread_scope_simdgroup);
  }
  if (fold_shared && simd_lane == 0)
    for (uint row = 0; row < Rows; ++row)
      shared_partials[simd_group * Rows + row] = gate_acc[row];
  q4_visit(accumulated, traversal, [&](ushort i) {
    auto index = accumulated.get_multidimensional_index(i);
    partials[(simd_group * Rows + index[1]) * TileN + index[0]] =
        accumulated[i];
  });
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  const uint row = thread_index / TileN;
  const uint column = thread_index % TileN;
  float total = 0.0f;
  for (uint s = 0; s < kMoeRouteSlices; ++s)
    total += partials[(s * Rows + row) * TileN + column];
  if (row < live_rows) {
    scores[ulong(row_base + row) * StorageN + expert_origin + column] = total;
  }
  if (fold_shared && column == 0 && row < live_rows) {
    float gate = 0.0f;
    for (uint s = 0; s < kMoeRouteSlices; ++s)
      gate += shared_partials[s * Rows + row];
    scores[ulong(params.rows) * StorageN + row_base + row] = gate;
  }
}

// 32 rows by 128 experts per threadgroup: all eight simdgroups run each
// quant group's matmul from the staged rows, accumulating the K slices in the
// same order as the 8-row tile.
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_route_scores_q8_m32(
    device bfloat *input [[buffer(0)]],
    device uint8_t *router_weights [[buffer(1)]],
    device bfloat *router_scales [[buffer(2)]],
    device bfloat *router_biases [[buffer(3)]],
    device float *scores [[buffer(4)]],
    device uint8_t *shared_weights [[buffer(5)]],
    device bfloat *shared_scales [[buffer(6)]],
    device bfloat *shared_biases [[buffer(7)]],
    constant MoeRouteParams &params [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = 32;
  constexpr uint TileN = 128;
  constexpr uint StorageN = 256;
  constexpr uint Simdgroups = 8;
  threadgroup uint4 staged_storage[Rows * 64 * 2 / 16];
  // Scales/biases and row sums alternate buffers so the next group's stores
  // never race the epilogue reads of the current one.
  threadgroup float parameters[2 * 2 * TileN];
  threadgroup float sums[2 * Rows];
  threadgroup float shared_partials[kMoeRouteSlices * Rows];
  const uint row_base = group.x * Rows;
  if (row_base >= params.rows)
    return;
  const uint live_rows = min(Rows, params.rows - row_base);
  const uint expert_origin = group.y * TileN;
  const uint quant_groups = params.input_size / 64;

  threadgroup bfloat *staged =
      reinterpret_cast<threadgroup bfloat *>(staged_storage);
  auto a = tensor(staged, dextents<int, 2>{64, int(Rows)},
                  array<int, 2>{1, 64});
  constexpr auto descriptor =
      matmul2d_descriptor(Rows, TileN, 64, false, true, false);
  matmul2d<descriptor, execution_simdgroups<Simdgroups>> operation;
  auto a_slice = a.slice<64, Rows>(0, 0);
  tensor<device uint8_t, dextents<int, 2>, tensor_inline> first_b(
      router_weights + ulong(expert_origin) * 64, dextents<int, 2>{64, TileN},
      array<int, 2>{1, 64});
  auto first_b_slice = first_b.slice<64, TileN>(0, 0);
  auto partial = operation.get_destination_cooperative_tensor<
      decltype(a_slice), decltype(first_b_slice), float>();
  auto slice_sum = operation.get_destination_cooperative_tensor<
      decltype(a_slice), decltype(first_b_slice), float>();
  auto total = operation.get_destination_cooperative_tensor<
      decltype(a_slice), decltype(first_b_slice), float>();
  const bool fullyOccupied =
      uint(total.get_capacity()) * (Simdgroups * 32u) == Rows * TileN;
  const auto traversal =
      fullyOccupied ? Q4Traversal::All : q4_traversal(total);
  q4_visit(total, traversal, [&](ushort i) { total[i] = 0.0f; });

  const bool fold_shared = params.shared == 1 && expert_origin == 0;
  const uint stage_row = thread_index / 8;
  const uint stage_column = (thread_index % 8) * 8;
  device const bfloat *stage_source =
      input +
      ulong(row_base + min(stage_row, live_rows - 1)) * params.input_size +
      stage_column;
  threadgroup uint4 *stage_destination = reinterpret_cast<threadgroup uint4 *>(
      staged + stage_row * 64 + stage_column);
  const bool scale_thread = thread_index < TileN;
  const uint parameter_column = expert_origin + thread_index % TileN;
  for (uint s = 0; s < kMoeRouteSlices; ++s) {
    float gate_acc[Rows / Simdgroups] = {};
    q4_visit(slice_sum, traversal, [&](ushort i) { slice_sum[i] = 0.0f; });
    const uint2 slice = moe_route_slice(s, quant_groups);
    for (uint quant_group = slice.x; quant_group < slice.y; ++quant_group) {
      const uint buffer = quant_group & 1;
      if (stage_row < live_rows) {
        stage_destination[0] = *reinterpret_cast<device const uint4 *>(
            stage_source + quant_group * 64);
      } else {
        stage_destination[0] = uint4(0);
      }
      threadgroup float *group_parameters = parameters + buffer * 2 * TileN;
      threadgroup float *group_sums = sums + buffer * Rows;
      const ulong parameter = ulong(quant_group) * StorageN + parameter_column;
      group_parameters[thread_index] =
          scale_thread ? float(router_scales[parameter])
                       : float(router_biases[parameter]);
      threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
      for (uint row = simd_group; row < Rows; row += Simdgroups) {
        const float sum = moe_route_row_sum(staged + row * 64, simd_lane);
        if (simd_lane == 0)
          group_sums[row] = sum;
      }
      tensor<device uint8_t, dextents<int, 2>, tensor_inline> b(
          router_weights +
              (ulong(quant_group) * StorageN + expert_origin) * 64,
          dextents<int, 2>{64, TileN}, array<int, 2>{1, 64});
      auto b_slice = b.slice<64, TileN>(0, 0);
      operation.run(a_slice, b_slice, partial);
      threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
      q4_visit(slice_sum, traversal,
               [&](ushort i) __attribute__((always_inline)) {
        auto index = slice_sum.get_multidimensional_index(i);
        slice_sum[i] = slice_sum[i] +
            moe_route_group_term(partial[i], group_parameters[index[0]],
                                 group_sums[index[1]],
                                 group_parameters[TileN + index[0]]);
      });
      if (fold_shared) {
        // The gate's group term in the same association as the 8-row
        // tile's: the simdgroup owning a row's sum accumulates that row's
        // gate, slice partials parking in slice order.
        device const uint8_t *gate =
            shared_weights + ulong(quant_group) * StorageN * 64;
        const float gate_scale =
            float(shared_scales[ulong(quant_group) * StorageN]);
        const float gate_bias =
            float(shared_biases[ulong(quant_group) * StorageN]);
        for (uint i = 0; i < Rows / Simdgroups; ++i) {
          const uint row = simd_group + i * Simdgroups;
          gate_acc[i] += moe_route_group_term(
              simd_sum(float(staged[row * 64 + simd_lane]) *
                           float(gate[simd_lane]) +
                       float(staged[row * 64 + simd_lane + 32]) *
                           float(gate[simd_lane + 32])),
              gate_scale, group_sums[row], gate_bias);
        }
      }
    }
    if (fold_shared && simd_lane == 0)
      for (uint i = 0; i < Rows / Simdgroups; ++i)
        shared_partials[s * Rows + simd_group + i * Simdgroups] = gate_acc[i];
    q4_visit(total, traversal,
             [&](ushort i) { total[i] = total[i] + slice_sum[i]; });
  }
  if (fold_shared)
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  q4_visit(total, traversal, [&](ushort i) {
    auto index = total.get_multidimensional_index(i);
    if (uint(index[1]) < live_rows) {
      scores[ulong(row_base + index[1]) * StorageN + expert_origin +
             index[0]] = total[i];
    }
  });
  if (fold_shared && thread_index < live_rows) {
    float gate = 0.0f;
    for (uint s = 0; s < kMoeRouteSlices; ++s)
      gate += shared_partials[s * Rows + thread_index];
    scores[ulong(params.rows) * StorageN + row_base + thread_index] = gate;
  }
}

// 16 rows by 64 experts per threadgroup: the same eight K slices as the
// 32-row tile with half the staged rows and half the expert columns, so wide
// decode batches re-read the router weights half as often as the 8-row tile.
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_route_scores_q8_m16(
    device bfloat *input [[buffer(0)]],
    device uint8_t *router_weights [[buffer(1)]],
    device bfloat *router_scales [[buffer(2)]],
    device bfloat *router_biases [[buffer(3)]],
    device float *scores [[buffer(4)]],
    device uint8_t *shared_weights [[buffer(5)]],
    device bfloat *shared_scales [[buffer(6)]],
    device bfloat *shared_biases [[buffer(7)]],
    constant MoeRouteParams &params [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Rows = 16;
  constexpr uint TileN = 64;
  constexpr uint StorageN = 256;
  constexpr uint Simdgroups = 8;
  threadgroup uint4 staged_storage[Rows * 64 * 2 / 16];
  threadgroup float parameters[2 * 2 * TileN];
  threadgroup float sums[2 * Rows];
  threadgroup float shared_partials[kMoeRouteSlices * Rows];
  const uint row_base = group.x * Rows;
  if (row_base >= params.rows)
    return;
  const uint live_rows = min(Rows, params.rows - row_base);
  const uint expert_origin = group.y * TileN;
  const uint quant_groups = params.input_size / 64;

  threadgroup bfloat *staged =
      reinterpret_cast<threadgroup bfloat *>(staged_storage);
  auto a = tensor(staged, dextents<int, 2>{64, int(Rows)},
                  array<int, 2>{1, 64});
  constexpr auto descriptor =
      matmul2d_descriptor(Rows, TileN, 64, false, true, false);
  matmul2d<descriptor, execution_simdgroups<Simdgroups>> operation;
  auto a_slice = a.slice<64, Rows>(0, 0);
  tensor<device uint8_t, dextents<int, 2>, tensor_inline> first_b(
      router_weights + ulong(expert_origin) * 64, dextents<int, 2>{64, TileN},
      array<int, 2>{1, 64});
  auto first_b_slice = first_b.slice<64, TileN>(0, 0);
  auto partial = operation.get_destination_cooperative_tensor<
      decltype(a_slice), decltype(first_b_slice), float>();
  auto slice_sum = operation.get_destination_cooperative_tensor<
      decltype(a_slice), decltype(first_b_slice), float>();
  auto total = operation.get_destination_cooperative_tensor<
      decltype(a_slice), decltype(first_b_slice), float>();
  const bool fullyOccupied =
      uint(total.get_capacity()) * (Simdgroups * 32u) == Rows * TileN;
  const auto traversal =
      fullyOccupied ? Q4Traversal::All : q4_traversal(total);
  q4_visit(total, traversal, [&](ushort i) { total[i] = 0.0f; });

  const bool fold_shared = params.shared == 1 && expert_origin == 0;
  const uint stage_row = thread_index / 8;
  const uint stage_column = (thread_index % 8) * 8;
  const bool stage_thread = stage_row < Rows;
  const uint parameter_column = expert_origin + thread_index % TileN;
  for (uint s = 0; s < kMoeRouteSlices; ++s) {
    float gate_acc[Rows / Simdgroups] = {};
    q4_visit(slice_sum, traversal, [&](ushort i) { slice_sum[i] = 0.0f; });
    const uint2 slice = moe_route_slice(s, quant_groups);
    for (uint quant_group = slice.x; quant_group < slice.y; ++quant_group) {
      const uint buffer = quant_group & 1;
      if (stage_thread) {
        device const bfloat *stage_source =
            input + ulong(row_base + min(stage_row, live_rows - 1)) *
                       params.input_size +
                   stage_column + quant_group * 64;
        threadgroup uint4 *stage_destination =
            reinterpret_cast<threadgroup uint4 *>(
                staged + stage_row * 64 + stage_column);
        stage_destination[0] = stage_row < live_rows
                                   ? *reinterpret_cast<device const uint4 *>(
                                         stage_source)
                                   : uint4(0);
      }
      threadgroup float *group_parameters = parameters + buffer * 2 * TileN;
      threadgroup float *group_sums = sums + buffer * Rows;
      const ulong parameter = ulong(quant_group) * StorageN + parameter_column;
      if (thread_index < 2 * TileN)
        group_parameters[thread_index] =
            thread_index < TileN ? float(router_scales[parameter])
                                 : float(router_biases[parameter]);
      threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
      for (uint row = simd_group; row < Rows; row += Simdgroups) {
        const float sum = moe_route_row_sum(staged + row * 64, simd_lane);
        if (simd_lane == 0)
          group_sums[row] = sum;
      }
      tensor<device uint8_t, dextents<int, 2>, tensor_inline> b(
          router_weights +
              (ulong(quant_group) * StorageN + expert_origin) * 64,
          dextents<int, 2>{64, TileN}, array<int, 2>{1, 64});
      auto b_slice = b.slice<64, TileN>(0, 0);
      operation.run(a_slice, b_slice, partial);
      threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
      q4_visit(slice_sum, traversal,
               [&](ushort i) __attribute__((always_inline)) {
        auto index = slice_sum.get_multidimensional_index(i);
        slice_sum[i] = slice_sum[i] +
            moe_route_group_term(partial[i], group_parameters[index[0]],
                                 group_sums[index[1]],
                                 group_parameters[TileN + index[0]]);
      });
      if (fold_shared) {
        device const uint8_t *gate =
            shared_weights + ulong(quant_group) * StorageN * 64;
        const float gate_scale =
            float(shared_scales[ulong(quant_group) * StorageN]);
        const float gate_bias =
            float(shared_biases[ulong(quant_group) * StorageN]);
        for (uint i = 0; i < Rows / Simdgroups; ++i) {
          const uint row = simd_group + i * Simdgroups;
          gate_acc[i] += moe_route_group_term(
              simd_sum(float(staged[row * 64 + simd_lane]) *
                           float(gate[simd_lane]) +
                       float(staged[row * 64 + simd_lane + 32]) *
                           float(gate[simd_lane + 32])),
              gate_scale, group_sums[row], gate_bias);
        }
      }
    }
    if (fold_shared && simd_lane == 0)
      for (uint i = 0; i < Rows / Simdgroups; ++i)
        shared_partials[s * Rows + simd_group + i * Simdgroups] = gate_acc[i];
    q4_visit(total, traversal,
             [&](ushort i) { total[i] = total[i] + slice_sum[i]; });
  }
  if (fold_shared)
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  q4_visit(total, traversal, [&](ushort i) {
    auto index = total.get_multidimensional_index(i);
    if (uint(index[1]) < live_rows) {
      scores[ulong(row_base + index[1]) * StorageN + expert_origin +
             index[0]] = total[i];
    }
  });
  if (fold_shared && thread_index < live_rows) {
    float gate = 0.0f;
    for (uint s = 0; s < kMoeRouteSlices; ++s)
      gate += shared_partials[s * Rows + thread_index];
    scores[ulong(params.rows) * StorageN + row_base + thread_index] = gate;
  }
}

// The shared expert's scalar gate weight of input `dimension`: the Q8 affine
// row of a packed model, or the F32 tensor of a GGUF (ffn_gate_inp_shexp),
// which runs unrounded.
struct MoeSharedGateQ8 {
  device uint8_t *weights;
  device bfloat *scales;
  device bfloat *biases;
};
struct MoeSharedGateF32 {
  device const float *weights;
};
// The gate logit already computed by the scores tile — one fp32 per row,
// parked past the expert columns at scores + rows * 256.
struct MoeSharedGateScores {
  device const float *scores;
};
inline float moe_shared_gate_weight(MoeSharedGateQ8 gate, uint dimension) {
  constexpr uint StorageN = 256;
  uint quant_group = dimension / 64;
  uint within_group = dimension % 64;
  ulong weight_index = ulong(quant_group) * StorageN * 64 + within_group;
  ulong parameter = ulong(quant_group) * StorageN;
  return float(gate.weights[weight_index]) * float(gate.scales[parameter]) +
         float(gate.biases[parameter]);
}
inline float moe_shared_gate_weight(MoeSharedGateF32 gate, uint dimension) {
  return gate.weights[dimension];
}

// One row per threadgroup: thread e holds expert e's score, the threadgroup
// reduces the shared expert's scalar gate with a fixed partial-sum order, and
// simdgroup 0 orders the experts, descending score then ascending id, which
// is the order the shape's routing and tie-break contract requires. Scores
// and routing weights are fp32. On 40,960 router rows each of real 35B prose,
// code and chat, top-8 sets chosen from bf16-rounded scores differ from the
// fp64 choice on 12-15% of rows (fp32: at most 0.0024%), and bf16 weights
// round 19-20% of the combine's outputs away from bf16 of its exact sum
// (fp32: 0.008%).
template <uint StorageN, class SharedGate>
inline void moe_route_select(device const float *scores, device bfloat *input,
                             SharedGate shared_gate, device uint *selected,
                             device float *routing_weights,
                             constant MoeRouteParams &params, uint group,
                             uint thread_index, uint simd_lane,
                             uint simd_group, threadgroup float *row_scores,
                             threadgroup float *ordered,
                             threadgroup float *scalar_partials,
                             threadgroup float *unnormalized_weights) {
  constexpr uint Simdgroups = StorageN / 32;
  constexpr uint ExpertsPerLane = StorageN / 32;
  const uint row = group;
  if (row >= params.rows)
    return;
  row_scores[thread_index] =
      thread_index < params.experts
          ? scores[ulong(row) * StorageN + thread_index]
          : -numeric_limits<float>::infinity();

  const ulong row_routes = ulong(row) * (params.top_k + 1);
  if constexpr (is_same_v<SharedGate, MoeSharedGateScores>) {
    if (thread_index == 0) {
      selected[row_routes + params.top_k] = params.experts;
      routing_weights[row_routes + params.top_k] =
          richengine_sigmoid(shared_gate.scores[row]);
    }
  } else {
    device bfloat *row_input = input + ulong(row) * params.input_size;
    float scalar = 0.0f;
    for (uint dimension = thread_index; dimension < params.input_size;
         dimension += StorageN) {
      scalar += float(row_input[dimension]) *
                moe_shared_gate_weight(shared_gate, dimension);
    }
    scalar = simd_sum(scalar);
    if (simd_lane == 0)
      scalar_partials[simd_group] = scalar;
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
    if (thread_index == 0) {
      float total = 0.0f;
      for (uint partial = 0; partial < Simdgroups; ++partial)
        total += scalar_partials[partial];
      selected[row_routes + params.top_k] = params.experts;
      routing_weights[row_routes + params.top_k] = richengine_sigmoid(total);
    }
  }
  // Every simdgroup's row_scores write is visible before simdgroup 0 orders
  // the experts.
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  if (simd_group != 0)
    return;
  // Lane l holds experts l, l + 32, ... Each rank takes the highest remaining
  // score and the lowest expert id among ties.
  float lane_scores[ExpertsPerLane];
  for (uint slot = 0; slot < ExpertsPerLane; ++slot)
    lane_scores[slot] = row_scores[simd_lane + 32 * slot];
  for (uint rank = 0; rank < params.top_k; ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
      if (lane_scores[slot] > best) {
        best = lane_scores[slot];
        best_slot = slot;
      }
    }
    const float row_best = simd_max(best);
    const uint candidate =
        best == row_best ? simd_lane + 32 * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner)
      lane_scores[best_slot] = -numeric_limits<float>::infinity();
    if (simd_lane == 0) {
      ordered[rank] = row_best;
      selected[row_routes + rank] = winner;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel,
                    thread_scope_simdgroup);
  // The denominator is rank- and lane-invariant: lane 0 accumulates it in
  // the same order and the simdgroup shares the one value.
  float denominator = 0.0f;
  if (simd_lane == 0) {
    for (uint other = 0; other < params.top_k; ++other) {
      const float weight =
          fast::exp2((ordered[other] - ordered[0]) * 1.44269504089f);
      unnormalized_weights[other] = weight;
      denominator += weight;
    }
  }
  denominator = simd_broadcast(denominator, 0);
  simdgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel,
                    thread_scope_simdgroup);
  for (uint rank = simd_lane; rank < params.top_k; rank += 32) {
    routing_weights[row_routes + rank] =
        unnormalized_weights[rank] / denominator;
  }
}

kernel void moe_route_select_q8(
    device const float *scores [[buffer(0)]],
    device uint *selected [[buffer(1)]],
    device float *routing_weights [[buffer(2)]],
    device bfloat *input [[buffer(3)]],
    device uint8_t *shared_weights [[buffer(4)]],
    device bfloat *shared_scales [[buffer(5)]],
    device bfloat *shared_biases [[buffer(6)]],
    constant MoeRouteParams &params [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float row_scores[256];
  threadgroup float ordered[256];
  threadgroup float scalar_partials[8];
  threadgroup float unnormalized_weights[256];
  // shared == 1: the scores tile parked the folded gate logit at
  // scores + rows * 256. shared == 2 (RICHENGINE_MOE_FOLDED_GATE_OFF):
  // re-dot the input against the gate planes, as the unfused select did.
  if (params.shared == 2)
    moe_route_select<256>(scores, input,
                          MoeSharedGateQ8{shared_weights, shared_scales,
                                          shared_biases},
                          selected, routing_weights, params, group, thread_index,
                          simd_lane, simd_group, row_scores, ordered,
                          scalar_partials, unnormalized_weights);
  else
    moe_route_select<256>(scores, nullptr,
                          MoeSharedGateScores{scores + ulong(params.rows) * 256},
                          selected, routing_weights, params, group, thread_index,
                          simd_lane, simd_group, row_scores, ordered,
                          scalar_partials, unnormalized_weights);
}

// The GGUF router: fp32 scores (kernels/shared/gguf_float.metal) and the F32
// shared-expert scalar gate.
kernel void moe_route_select_f32(
    device const float *scores [[buffer(0)]],
    device bfloat *input [[buffer(1)]],
    device const float *shared_gate [[buffer(2)]],
    device uint *selected [[buffer(3)]],
    device float *routing_weights [[buffer(4)]],
    constant MoeRouteParams &params [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float row_scores[256];
  threadgroup float ordered[256];
  threadgroup float scalar_partials[8];
  threadgroup float unnormalized_weights[256];
  moe_route_select<256>(scores, input, MoeSharedGateF32{shared_gate}, selected,
                        routing_weights, params, group, thread_index, simd_lane,
                        simd_group, row_scores, ordered, scalar_partials,
                        unnormalized_weights);
}

// The wide GGUF router select: the same ordering and scalar-gate reduction
// as moe_route_select_f32 over rows parked 512 score slots apart.
kernel void moe_route_select_f32_e512(
    device const float *scores [[buffer(0)]],
    device bfloat *input [[buffer(1)]],
    device const float *shared_gate [[buffer(2)]],
    device uint *selected [[buffer(3)]],
    device float *routing_weights [[buffer(4)]],
    constant MoeRouteParams &params [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float row_scores[512];
  threadgroup float ordered[512];
  threadgroup float scalar_partials[16];
  threadgroup float unnormalized_weights[512];
  moe_route_select<512>(scores, input, MoeSharedGateF32{shared_gate}, selected,
                        routing_weights, params, group, thread_index, simd_lane,
                        simd_group, row_scores, ordered, scalar_partials,
                        unnormalized_weights);
}

// RICHENGINE_MOE_UNION (ops/MoE.cpp, abi/MoE.h): keep the `budget` routed
// experts with the largest summed routing weight across the dispatch's
// rows; the rest lose every route to ~0u and weight 0, which the grouping
// keeps out of the tiles and moe_combine multiplies away. The shared
// route's expert id equals `experts`, so it is never a candidate. Ties
// break to the lower id so the winner set is deterministic.
template <uint Experts>
inline void moe_route_cap_run(device uint *selected, device float *weights,
                              constant MoeCapParams &params,
                              threadgroup atomic_float *mass,
                              threadgroup float *massPlain,
                              threadgroup bool *keep,
                              uint thread_index, uint threads) {
  const uint routes = params.rows * params.routes_per_row;
  if (thread_index < Experts)
    atomic_store_explicit(&mass[thread_index], 0.0f, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  for (uint route = thread_index; route < routes; route += threads) {
    const uint e = selected[route];
    if (e < params.experts)
      atomic_fetch_add_explicit(&mass[e], weights[route],
                                memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  if (thread_index < Experts)
    massPlain[thread_index] =
        atomic_load_explicit(&mass[thread_index], memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  if (thread_index < Experts) {
    const float mine = massPlain[thread_index];
    uint rank = 0;
    for (uint e = 0; e < Experts; ++e) {
      const float theirs = massPlain[e];
      rank += theirs > mine || (theirs == mine && e < thread_index);
    }
    keep[thread_index] = rank < params.budget;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  for (uint route = thread_index; route < routes; route += threads) {
    const uint e = selected[route];
    if (e < params.experts && !keep[e]) {
      selected[route] = ~0u;
      weights[route] = 0.0f;
    }
  }
}

kernel void moe_route_cap(
    device uint *selected [[buffer(0)]],
    device float *weights [[buffer(1)]],
    constant MoeCapParams &params [[buffer(2)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  constexpr uint Experts = 256;
  threadgroup atomic_float mass[Experts];
  threadgroup float massPlain[Experts];
  threadgroup bool keep[Experts];
  moe_route_cap_run<Experts>(selected, weights, params, mass, massPlain,
                             keep, thread_index, threads);
}

// The wide union cap, one expert slot per thread of the 512-thread dispatch.
kernel void moe_route_cap_e512(
    device uint *selected [[buffer(0)]],
    device float *weights [[buffer(1)]],
    constant MoeCapParams &params [[buffer(2)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  constexpr uint Experts = 512;
  threadgroup atomic_float mass[Experts];
  threadgroup float massPlain[Experts];
  threadgroup bool keep[Experts];
  moe_route_cap_run<Experts>(selected, weights, params, mass, massPlain,
                             keep, thread_index, threads);
}

// Cache-conditional expert skipping. A routed expert that is absent from the
// arena slot table and whose normalized routed share is below the threshold
// is dead-marked before grouping. Survivors are rescaled to the shape's
// weight scale, absorbing the skipped mass without changing their relative
// weights. The row's strongest route is never skipped: a row whose nine
// winners are all low-weight misses still has one authoritative expert.
// Only the first top_k routes are candidates; a trailing shared-expert route
// is outside the routed mass and always remains live.
kernel void moe_route_cache_skip(
    device uint *selected [[buffer(0)]],
    device float *weights [[buffer(1)]],
    device const uint *slot_table [[buffer(2)]],
    constant MoeCacheSkipParams &params [[buffer(3)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= params.rows || !params.top_k || params.weight_scale <= 0.0f)
    return;
  const uint base = row * params.routes_per_row;
  uint best_rank = 0;
  float best_weight = -numeric_limits<float>::infinity();
  for (uint rank = 0; rank < params.top_k; ++rank) {
    const float weight = weights[base + rank];
    if (weight > best_weight) {
      best_weight = weight;
      best_rank = rank;
    }
  }
  bool skipped = false;
  float kept = 0.0f;
  for (uint rank = 0; rank < params.top_k; ++rank) {
    const uint at = base + rank;
    const uint expert = selected[at];
    const float weight = weights[at];
    const bool missing = expert < params.experts && slot_table[expert] == ~0u;
    const bool low = weight / params.weight_scale < params.threshold;
    if (missing && low && rank != best_rank) {
      selected[at] = ~0u;
      weights[at] = 0.0f;
      skipped = true;
    } else {
      kept += weight;
    }
  }
  if (!skipped || kept <= 0.0f)
    return;
  const float scale = params.weight_scale / kept;
  for (uint rank = 0; rank < params.top_k; ++rank) {
    const uint at = base + rank;
    if (selected[at] != ~0u)
      weights[at] *= scale;
  }
}

// Token-lead hidden-state extrapolation. Row zero of every verify lane is
// carried forward at each MoE block; the next-token router hint reads a
// first-order extrapolation of that carrier. This is a hint-only path: exact
// routing always recomputes from the authoritative hidden state.
kernel void moe_hidden_delta_predict(
    device const bfloat *current [[buffer(0)]],
    device bfloat *previous [[buffer(1)]],
    device uint *valid [[buffer(2)]],
    device bfloat *predicted [[buffer(3)]],
    constant MoeHiddenDeltaParams &params [[buffer(4)]],
    uint position [[thread_position_in_grid]]) {
  if (!params.width || position >= params.lanes * params.width)
    return;
  const uint lane = position / params.width;
  const uint column = position - lane * params.width;
  const uint source = (lane * params.lane_rows) * params.width + column;
  const uint compact = lane * params.width + column;
  const float now = float(current[source]);
  const float before = valid[lane] ? float(previous[compact]) : now;
  const float next = now + params.delta * (now - before);
  previous[compact] = bfloat(now);
  predicted[compact] = bfloat(next);
  valid[lane] = 1u;
}

// Sorts one command's routes by expert. Tile t covers grouped rows
// [t * tile_rows, (t + 1) * tile_rows) of a single expert; the rows past
// that expert's last route that its last tile's matmul reads
// (moe_matmul_rows) carry the route ~0u. One threadgroup covers all routes
// and thread e owns expert e's count, offsets and tile descriptors. The
// shared expert's tiles follow the routed tiles and hold every row in order
// (shared == 1), or no descriptors at all when the dense shared-expert
// dispatches run (shared == 2, RICHENGINE_MOE_SHARED_DENSE): its rows keep
// the grouped rows past the routed tiles, which moe_shared_*_q4 writes and
// moe_combine reads.
// verify_rows routes each lane's live rows alone (moe_group_routes_verified,
// abi/MoE.h): row r of lane r / lane_rows past its verify count keeps its
// routed routes out of every tile, its route rows ~0u.
template <uint Experts>
inline void moe_group_routes_run(
    device const uint *selected,
    device MoeTileDescriptor *tiles,
    device uint *tile_count,
    device uint *grouped_routes,
    device uint *route_rows,
    device const uint *verify_rows,
    constant MoeGroupParams &params,
    threadgroup atomic_uint *counts,
    threadgroup atomic_uint *cursors,
    threadgroup uint *tile_offsets,
    threadgroup uint *simd_totals,
    threadgroup uint &routed_tiles,
    uint thread_index, uint simd_lane, uint simd_group, uint threads) {
  constexpr uint Simdgroups = Experts / 32;
  const uint routes_per_row = params.top_k + (params.shared != 0);
  const uint routes = params.rows * routes_per_row;
  const auto dead = [&](uint route) {
    // The union cap dead-marks its losers' routes (~0u) in place.
    if (selected[route] == ~0u)
      return true;
    if (!verify_rows)
      return false;
    const uint row = route / routes_per_row;
    const uint lane = row / params.lane_rows;
    return row % params.lane_rows >=
           min(verify_rows[lane], params.lane_rows);
  };
  if (thread_index < Experts) {
    atomic_store_explicit(&counts[thread_index], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursors[thread_index], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  for (uint route = thread_index; route < routes; route += threads) {
    if ((!params.shared || route % routes_per_row != params.top_k) &&
        !dead(route)) {
      atomic_fetch_add_explicit(&counts[selected[route]], 1u,
                                memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);

  // Threads past Experts (threadgroups wider than 256) help count and
  // scatter below but hold no per-expert state.
  if (thread_index < Experts) {
    uint count = atomic_load_explicit(&counts[thread_index], memory_order_relaxed);
    uint expert_tiles = (count + params.tile_rows - 1) / params.tile_rows;
    uint prefix = simd_prefix_exclusive_sum(expert_tiles);
    if (simd_lane == 31)
      simd_totals[simd_group] = prefix + expert_tiles;
    tile_offsets[thread_index] = prefix;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  if (thread_index < Experts) {
    uint count = atomic_load_explicit(&counts[thread_index], memory_order_relaxed);
    uint expert_tiles = (count + params.tile_rows - 1) / params.tile_rows;
    uint tile_offset = tile_offsets[thread_index];
    for (uint group = 0; group < simd_group; ++group)
      tile_offset += simd_totals[group];
    tile_offsets[thread_index] = tile_offset;
    if (thread_index == Experts - 1)
      routed_tiles = tile_offset + expert_tiles;
    for (uint tile = 0; tile < expert_tiles; ++tile) {
      tiles[tile_offset + tile] = MoeTileDescriptor{
          thread_index, min(params.tile_rows, count - tile * params.tile_rows)};
    }
    if (expert_tiles) {
      const uint last = tile_offset + expert_tiles - 1;
      const uint live = count - (expert_tiles - 1) * params.tile_rows;
      for (uint row = tile_offset * params.tile_rows + count;
           row < last * params.tile_rows + moe_matmul_rows(live, params.tile_rows);
           ++row)
        grouped_routes[row] = ~0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  for (uint route = thread_index; route < routes; route += threads) {
    if (params.shared && route % routes_per_row == params.top_k)
      continue;
    if (dead(route)) {
      // A dead row's routes stay out of every tile; moe_combine skips the
      // ~0u route row.
      route_rows[route] = ~0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  // Scatter each expert in route order. The atomic-cursor form had the same
  // grouping invariant but not a stable permutation: replaying one command
  // could place a row in a different tile lane, which changes bitwise tile
  // numerics and makes serial greedy requests diverge. One thread per
  // expert scans the route list; routes are few beside the expert matmuls,
  // and the scan is fully parallel across experts.
  if (thread_index < Experts) {
    uint cursor = 0;
    // Row-major scan of the same ascending route order: the row's verify
    // deadness, its division and its verify_rows load hoist out of the
    // per-route iterations, and selected[route] loads once — the scatter's
    // own stores keep the compiler from reusing the dead() check's read.
    for (uint row = 0; row < params.rows; ++row) {
      bool row_dead = false;
      if (verify_rows) {
        const uint lane = row / params.lane_rows;
        row_dead =
            row % params.lane_rows >= min(verify_rows[lane], params.lane_rows);
      }
      for (uint slot = 0; slot < routes_per_row; ++slot) {
        if (params.shared && slot == params.top_k)
          continue;
        const uint route = row * routes_per_row + slot;
        const uint expert = selected[route];
        if (expert == ~0u || row_dead || expert != thread_index)
          continue;
        const uint grouped =
            tile_offsets[thread_index] * params.tile_rows + cursor++;
        grouped_routes[grouped] = route;
        route_rows[route] = grouped;
      }
    }
  }

  // The shared expert's tiles hold every row in order — dead rows included,
  // their outputs simply unread. Under the dense shared dispatch (shared ==
  // 2) no descriptors are emitted: the rows' routes still aim at the grouped
  // rows past the routed tiles, where the dense pass writes.
  const uint shared_tiles =
      params.shared == 1
          ? (params.rows + params.tile_rows - 1) / params.tile_rows
          : 0;
  const uint shared_base = routed_tiles * params.tile_rows;
  if (shared_tiles) {
    const uint shared_rows =
        (shared_tiles - 1) * params.tile_rows +
        moe_matmul_rows(params.rows - (shared_tiles - 1) * params.tile_rows,
                        params.tile_rows);
    for (uint tile = thread_index; tile < shared_tiles; tile += threads) {
      tiles[routed_tiles + tile] = MoeTileDescriptor{
          params.experts,
          min(params.tile_rows, params.rows - tile * params.tile_rows)};
    }
    for (uint row = thread_index; row < shared_rows; row += threads) {
      if (row < params.rows) {
        uint route = row * routes_per_row + params.top_k;
        grouped_routes[shared_base + row] = route;
        route_rows[route] = shared_base + row;
      } else {
        grouped_routes[shared_base + row] = ~0u;
      }
    }
  } else if (params.shared) {
    for (uint row = thread_index; row < params.rows; row += threads)
      route_rows[row * routes_per_row + params.top_k] = shared_base + row;
  }
  if (params.stats) {
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
    if (thread_index < Experts) {
      const uint live = atomic_load_explicit(&counts[thread_index],
                                             memory_order_relaxed) != 0u;
      const uint partial = simd_sum(live);
      if (simd_lane == 0)
        simd_totals[simd_group] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
    if (thread_index == 0) {
      uint live_experts = 0;
      for (uint group = 0; group < Simdgroups; ++group)
        live_experts += simd_totals[group];
      device MoeStatsRecord *ring = reinterpret_cast<device MoeStatsRecord *>(
          reinterpret_cast<device char *>(tile_count) + kMoeStatsLogOffset);
      ring[(params.stats - 1) % kMoeStatsLogSlots] =
          MoeStatsRecord{params.stats, params.rows, live_experts,
                         routed_tiles + shared_tiles};
    }
  }
  if (thread_index == 0) {
    const uint tiles_live = routed_tiles + shared_tiles;
    *tile_count = tiles_live;
    if (params.gate_up_columns) {
      // A zero-tile step launches only the existing guarded tile-zero work.
      const uint launch_tiles = max(1u, tiles_live);
      device uint *gate_up = tile_count + kMoeGateUpGridOffset / sizeof(uint);
      device uint *down = tile_count + kMoeDownGridOffset / sizeof(uint);
      gate_up[0] = params.tile_major ? launch_tiles : params.gate_up_columns;
      gate_up[1] = params.tile_major ? params.gate_up_columns : launch_tiles;
      gate_up[2] = 1;
      down[0] = params.tile_major ? launch_tiles : params.down_columns;
      down[1] = params.tile_major ? params.down_columns : launch_tiles;
      down[2] = 1;
    }
  }
}

kernel void moe_group_routes(
    device const uint *selected [[buffer(0)]],
    device MoeTileDescriptor *tiles [[buffer(1)]],
    device uint *tile_count [[buffer(2)]],
    device uint *grouped_routes [[buffer(3)]],
    device uint *route_rows [[buffer(4)]],
    constant MoeGroupParams &params [[buffer(5)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  constexpr uint Experts = 256;
  threadgroup atomic_uint counts[Experts];
  threadgroup atomic_uint cursors[Experts];
  threadgroup uint tile_offsets[Experts];
  threadgroup uint simd_totals[8];
  threadgroup uint routed_tiles;
  moe_group_routes_run<256>(selected, tiles, tile_count, grouped_routes, route_rows,
                       nullptr, params, counts, cursors, tile_offsets,
                       simd_totals, routed_tiles, thread_index, simd_lane,
                       simd_group, threads);
}

// A verify step's grouping (abi/MoE.h): each lane's live rows alone route.
kernel void moe_group_routes_verified(
    device const uint *selected [[buffer(0)]],
    device MoeTileDescriptor *tiles [[buffer(1)]],
    device uint *tile_count [[buffer(2)]],
    device uint *grouped_routes [[buffer(3)]],
    device uint *route_rows [[buffer(4)]],
    device const uint *verify_rows [[buffer(5)]],
    constant MoeGroupParams &params [[buffer(6)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  constexpr uint Experts = 256;
  threadgroup atomic_uint counts[Experts];
  threadgroup atomic_uint cursors[Experts];
  threadgroup uint tile_offsets[Experts];
  threadgroup uint simd_totals[8];
  threadgroup uint routed_tiles;
  moe_group_routes_run<256>(selected, tiles, tile_count, grouped_routes, route_rows,
                       verify_rows, params, counts, cursors, tile_offsets,
                       simd_totals, routed_tiles, thread_index, simd_lane,
                       simd_group, threads);
}

// The wide grouping: 512 expert slots of per-expert state. As in the narrow
// kernel, threads past the expert slots only help the counting and scatter
// loops; the per-expert prefix covers the first 512 threads' 16 simdgroups.
kernel void moe_group_routes_e512(
    device const uint *selected [[buffer(0)]],
    device MoeTileDescriptor *tiles [[buffer(1)]],
    device uint *tile_count [[buffer(2)]],
    device uint *grouped_routes [[buffer(3)]],
    device uint *route_rows [[buffer(4)]],
    constant MoeGroupParams &params [[buffer(5)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  constexpr uint Experts = 512;
  threadgroup atomic_uint counts[Experts];
  threadgroup atomic_uint cursors[Experts];
  threadgroup uint tile_offsets[Experts];
  threadgroup uint simd_totals[Experts / 32];
  threadgroup uint routed_tiles;
  moe_group_routes_run<512>(selected, tiles, tile_count, grouped_routes,
                            route_rows, nullptr, params, counts, cursors,
                            tile_offsets, simd_totals, routed_tiles,
                            thread_index, simd_lane, simd_group, threads);
}

// The wide verify-step grouping (abi/MoE.h): each lane's live rows alone.
kernel void moe_group_routes_verified_e512(
    device const uint *selected [[buffer(0)]],
    device MoeTileDescriptor *tiles [[buffer(1)]],
    device uint *tile_count [[buffer(2)]],
    device uint *grouped_routes [[buffer(3)]],
    device uint *route_rows [[buffer(4)]],
    device const uint *verify_rows [[buffer(5)]],
    constant MoeGroupParams &params [[buffer(6)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  constexpr uint Experts = 512;
  threadgroup atomic_uint counts[Experts];
  threadgroup atomic_uint cursors[Experts];
  threadgroup uint tile_offsets[Experts];
  threadgroup uint simd_totals[Experts / 32];
  threadgroup uint routed_tiles;
  moe_group_routes_run<512>(selected, tiles, tile_count, grouped_routes,
                            route_rows, verify_rows, params, counts, cursors,
                            tile_offsets, simd_totals, routed_tiles,
                            thread_index, simd_lane, simd_group, threads);
}

// The sigmoid-gated MoE router (GGUF expert_gating_func 2, LFM2-MoE): expert
// e's selection key is sigmoid(score_e) + bias_e, and the top_k winners'
// routing weights are their sigmoid scores normalized over the winners —
// there is no shared expert, so a row's routes are its top_k alone. One row
// per threadgroup; simdgroup 0 orders the experts descending key, ascending
// id, like the softmax select above.
kernel void moe_route_select_sigmoid(
    device const float *scores [[buffer(0)]],
    device const float *expert_bias [[buffer(1)]],
    device uint *selected [[buffer(2)]],
    device float *routing_weights [[buffer(3)]],
    constant MoeRouteParams &params [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint StorageN = 256;
  constexpr uint ExpertsPerLane = StorageN / 32;
  const uint row = group;
  if (row >= params.rows)
    return;
  threadgroup float row_probs[256];
  threadgroup float row_keys[256];
  threadgroup float ordered[256];
  const bool live = thread_index < params.experts;
  const float prob =
      live ? richengine_sigmoid(scores[ulong(row) * StorageN + thread_index])
           : 0.0f;
  row_probs[thread_index] = prob;
  row_keys[thread_index] =
      live ? prob + expert_bias[thread_index]
           : -numeric_limits<float>::infinity();
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  const ulong row_routes = ulong(row) * params.top_k;
  if (simd_group != 0)
    return;
  // Lane l holds experts l, l + 32, ... Each rank takes the highest
  // remaining key and the lowest expert id among ties.
  float lane_keys[ExpertsPerLane];
  for (uint slot = 0; slot < ExpertsPerLane; ++slot)
    lane_keys[slot] = row_keys[simd_lane + 32 * slot];
  for (uint rank = 0; rank < params.top_k; ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
      if (lane_keys[slot] > best) {
        best = lane_keys[slot];
        best_slot = slot;
      }
    }
    const float row_best = simd_max(best);
    const uint candidate =
        best == row_best ? simd_lane + 32 * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner)
      lane_keys[best_slot] = -numeric_limits<float>::infinity();
    if (simd_lane == 0) {
      ordered[rank] = row_probs[winner];
      selected[row_routes + rank] = winner;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel,
                    thread_scope_simdgroup);
  // norm_topk_prob: the winners' sigmoid scores over their sum, times the
  // routed scaling factor (1.0 on every shape but Nemotron's).
  float denominator = 0.0f;
  if (simd_lane == 0) {
    for (uint other = 0; other < params.top_k; ++other)
      denominator += ordered[other];
  }
  denominator = simd_broadcast(denominator, 0);
  for (uint rank = simd_lane; rank < params.top_k; rank += 32)
    routing_weights[row_routes + rank] =
        ordered[rank] / denominator * params.weight_scale;
}

// The sigmoid-gated select for a block whose shared expert carries no scalar
// gate (ops::MoE's sharedExpertUnitWeight, NVIDIA Nemotron): the routed keys
// and weights are moe_route_select_sigmoid's — sigmoid score plus per-expert
// bias to order, the winners' sigmoid scores normalized — and the row's
// route block is top_k + 1 long, its last route the shared expert (id
// `experts`) at weight 1, which the combine multiplies straight in.
kernel void moe_route_select_sigmoid_shared(
    device const float *scores [[buffer(0)]],
    device const float *expert_bias [[buffer(1)]],
    device uint *selected [[buffer(2)]],
    device float *routing_weights [[buffer(3)]],
    constant MoeRouteParams &params [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint StorageN = 256;
  constexpr uint ExpertsPerLane = StorageN / 32;
  const uint row = group;
  if (row >= params.rows)
    return;
  threadgroup float row_probs[256];
  threadgroup float row_keys[256];
  threadgroup float ordered[256];
  const bool live = thread_index < params.experts;
  const float prob =
      live ? richengine_sigmoid(scores[ulong(row) * StorageN + thread_index])
           : 0.0f;
  row_probs[thread_index] = prob;
  row_keys[thread_index] =
      live ? prob + expert_bias[thread_index]
           : -numeric_limits<float>::infinity();
  const ulong row_routes = ulong(row) * (params.top_k + 1);
  if (thread_index == 0) {
    selected[row_routes + params.top_k] = params.experts;
    routing_weights[row_routes + params.top_k] = 1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  if (simd_group != 0)
    return;
  // Lane l holds experts l, l + 32, ... Each rank takes the highest
  // remaining key and the lowest expert id among ties.
  float lane_keys[ExpertsPerLane];
  for (uint slot = 0; slot < ExpertsPerLane; ++slot)
    lane_keys[slot] = row_keys[simd_lane + 32 * slot];
  for (uint rank = 0; rank < params.top_k; ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
      if (lane_keys[slot] > best) {
        best = lane_keys[slot];
        best_slot = slot;
      }
    }
    const float row_best = simd_max(best);
    const uint candidate =
        best == row_best ? simd_lane + 32 * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner)
      lane_keys[best_slot] = -numeric_limits<float>::infinity();
    if (simd_lane == 0) {
      ordered[rank] = row_probs[winner];
      selected[row_routes + rank] = winner;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel,
                    thread_scope_simdgroup);
  // norm_topk_prob: the winners' sigmoid scores over their sum, times
  // weight_scale — NVIDIA Nemotron's routed scaling factor 2.5, which the
  // shape sets only on this unit-weight shared-expert select.
  float denominator = 0.0f;
  if (simd_lane == 0) {
    for (uint other = 0; other < params.top_k; ++other)
      denominator += ordered[other];
  }
  denominator = simd_broadcast(denominator, 0);
  for (uint rank = simd_lane; rank < params.top_k; rank += 32)
    routing_weights[row_routes + rank] =
        ordered[rank] / denominator * params.weight_scale;
}

// The wide sigmoid-gated select: moe_route_select_sigmoid's ordering and
// normalized weights over rows parked 512 score slots apart, one expert slot
// per thread of the 512-thread dispatch.
kernel void moe_route_select_sigmoid_e512(
    device const float *scores [[buffer(0)]],
    device const float *expert_bias [[buffer(1)]],
    device uint *selected [[buffer(2)]],
    device float *routing_weights [[buffer(3)]],
    constant MoeRouteParams &params [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint StorageN = 512;
  constexpr uint ExpertsPerLane = StorageN / 32;
  const uint row = group;
  if (row >= params.rows)
    return;
  threadgroup float row_probs[512];
  threadgroup float row_keys[512];
  threadgroup float ordered[512];
  const bool live = thread_index < params.experts;
  const float prob =
      live ? richengine_sigmoid(scores[ulong(row) * StorageN + thread_index])
           : 0.0f;
  row_probs[thread_index] = prob;
  row_keys[thread_index] =
      live ? prob + expert_bias[thread_index]
           : -numeric_limits<float>::infinity();
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  const ulong row_routes = ulong(row) * params.top_k;
  if (simd_group != 0)
    return;
  float lane_keys[ExpertsPerLane];
  for (uint slot = 0; slot < ExpertsPerLane; ++slot)
    lane_keys[slot] = row_keys[simd_lane + 32 * slot];
  for (uint rank = 0; rank < params.top_k; ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
      if (lane_keys[slot] > best) {
        best = lane_keys[slot];
        best_slot = slot;
      }
    }
    const float row_best = simd_max(best);
    const uint candidate =
        best == row_best ? simd_lane + 32 * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner)
      lane_keys[best_slot] = -numeric_limits<float>::infinity();
    if (simd_lane == 0) {
      ordered[rank] = row_probs[winner];
      selected[row_routes + rank] = winner;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel,
                    thread_scope_simdgroup);
  float denominator = 0.0f;
  if (simd_lane == 0) {
    for (uint other = 0; other < params.top_k; ++other)
      denominator += ordered[other];
  }
  denominator = simd_broadcast(denominator, 0);
  for (uint rank = simd_lane; rank < params.top_k; rank += 32)
    routing_weights[row_routes + rank] =
        ordered[rank] / denominator * params.weight_scale;
}

// The wide unit-weight shared select: moe_route_select_sigmoid_shared's
// routed order and weights over 512 score slots, with the shared route still
// appended at weight 1.
kernel void moe_route_select_sigmoid_shared_e512(
    device const float *scores [[buffer(0)]],
    device const float *expert_bias [[buffer(1)]],
    device uint *selected [[buffer(2)]],
    device float *routing_weights [[buffer(3)]],
    constant MoeRouteParams &params [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint StorageN = 512;
  constexpr uint ExpertsPerLane = StorageN / 32;
  const uint row = group;
  if (row >= params.rows)
    return;
  threadgroup float row_probs[512];
  threadgroup float row_keys[512];
  threadgroup float ordered[512];
  const bool live = thread_index < params.experts;
  const float prob =
      live ? richengine_sigmoid(scores[ulong(row) * StorageN + thread_index])
           : 0.0f;
  row_probs[thread_index] = prob;
  row_keys[thread_index] =
      live ? prob + expert_bias[thread_index]
           : -numeric_limits<float>::infinity();
  const ulong row_routes = ulong(row) * (params.top_k + 1);
  if (thread_index == 0) {
    selected[row_routes + params.top_k] = params.experts;
    routing_weights[row_routes + params.top_k] = 1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  if (simd_group != 0)
    return;
  float lane_keys[ExpertsPerLane];
  for (uint slot = 0; slot < ExpertsPerLane; ++slot)
    lane_keys[slot] = row_keys[simd_lane + 32 * slot];
  for (uint rank = 0; rank < params.top_k; ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
      if (lane_keys[slot] > best) {
        best = lane_keys[slot];
        best_slot = slot;
      }
    }
    const float row_best = simd_max(best);
    const uint candidate =
        best == row_best ? simd_lane + 32 * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner)
      lane_keys[best_slot] = -numeric_limits<float>::infinity();
    if (simd_lane == 0) {
      ordered[rank] = row_probs[winner];
      selected[row_routes + rank] = winner;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel,
                    thread_scope_simdgroup);
  float denominator = 0.0f;
  if (simd_lane == 0) {
    for (uint other = 0; other < params.top_k; ++other)
      denominator += ordered[other];
  }
  denominator = simd_broadcast(denominator, 0);
  for (uint rank = simd_lane; rank < params.top_k; rank += 32)
    routing_weights[row_routes + rank] =
        ordered[rank] / denominator * params.weight_scale;
}

// One row's sigmoid-gated select on a single simdgroup: lane l holds
// experts l, l + 32, ... as selection probabilities in lane_probs and keys
// (prob + bias) in lane_keys, and each rank takes the highest remaining key
// and the lowest expert id among ties, exactly as moe_route_select_sigmoid
// orders them. Lane 0 records the winners' probabilities in row_ordered
// (top_k entries) for the norm_topk_prob weights.
inline void moe_sigmoid_select_row(device uint *selected,
                                   device float *routing_weights,
                                   constant MoeRouteParams &params, uint row,
                                   threadgroup float *row_ordered,
                                   thread float *lane_probs,
                                   thread float *lane_keys, uint simd_lane) {
  constexpr uint ExpertsPerLane = 256 / 32;
  const ulong row_routes = ulong(row) * params.top_k;
  for (uint rank = 0; rank < params.top_k; ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
      if (lane_keys[slot] > best) {
        best = lane_keys[slot];
        best_slot = slot;
      }
    }
    const float row_best = simd_max(best);
    const uint candidate =
        best == row_best ? simd_lane + 32 * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner)
      lane_keys[best_slot] = -numeric_limits<float>::infinity();
    // The winning lane holds the winner's selection prob at best_slot.
    const float prob = simd_broadcast(lane_probs[best_slot], winner & 31);
    if (simd_lane == 0) {
      row_ordered[rank] = prob;
      selected[row_routes + rank] = winner;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel,
                    thread_scope_simdgroup);
  // norm_topk_prob: the winners' sigmoid scores over their sum, times the
  // routed scaling factor (Nemotron's 2.5; 1.0 elsewhere).
  float denominator = 0.0f;
  if (simd_lane == 0) {
    for (uint other = 0; other < params.top_k; ++other)
      denominator += row_ordered[other];
  }
  denominator = simd_broadcast(denominator, 0);
  for (uint rank = simd_lane; rank < params.top_k; rank += 32)
    routing_weights[row_routes + rank] =
        row_ordered[rank] / denominator * params.weight_scale;
}

// The sigmoid-gated select fused with route grouping, for the small row
// counts of a decode step: the threadgroup's eight simdgroups each select
// one row at a time — lane l holds experts l, l + 32, ... — then the
// threadgroup sorts the routes by expert as moe_group_routes does. One
// dispatch covers both passes, so the selected experts never leave the
// threadgroup's view between them.
kernel void moe_route_group_sigmoid(
    device const float *scores [[buffer(0)]],
    device const float *expert_bias [[buffer(1)]],
    device uint *selected [[buffer(2)]],
    device float *routing_weights [[buffer(3)]],
    device MoeTileDescriptor *tiles [[buffer(4)]],
    device uint *tile_count [[buffer(5)]],
    device uint *grouped_routes [[buffer(6)]],
    device uint *route_rows [[buffer(7)]],
    constant MoeRouteGroupParams &params [[buffer(8)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  constexpr uint StorageN = 256;
  constexpr uint ExpertsPerLane = StorageN / 32;
  constexpr uint Simdgroups = 8;
  threadgroup float ordered[Simdgroups * StorageN];
  for (uint row = simd_group; row < params.route.rows; row += Simdgroups) {
    float lane_keys[ExpertsPerLane];
    float lane_probs[ExpertsPerLane];
    for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
      const uint expert = simd_lane + 32 * slot;
      const bool live = expert < params.route.experts;
      const float prob =
          live ? richengine_sigmoid(scores[ulong(row) * StorageN + expert])
               : 0.0f;
      lane_probs[slot] = prob;
      lane_keys[slot] = live ? prob + expert_bias[expert]
                             : -numeric_limits<float>::infinity();
    }
    moe_sigmoid_select_row(selected, routing_weights, params.route, row,
                           ordered + simd_group * StorageN, lane_probs,
                           lane_keys, simd_lane);
  }
  // The routes this threadgroup just wrote are read back below.
  threadgroup_barrier(mem_flags::mem_device);
  constexpr uint Experts = 256;
  threadgroup atomic_uint counts[Experts];
  threadgroup atomic_uint cursors[Experts];
  threadgroup uint tile_offsets[Experts];
  threadgroup uint simd_totals[8];
  threadgroup uint routed_tiles;
  moe_group_routes_run<256>(selected, tiles, tile_count, grouped_routes, route_rows,
                       nullptr, params.group, counts, cursors, tile_offsets,
                       simd_totals, routed_tiles, thread_index, simd_lane,
                       simd_group, threads);
}

// Copies the final dense row block into one zero-padded tile. The GGUF
// shared expert's composition-invariant prefill runs that ragged block on
// the full staged matmul; rows past `rows` must exist and read as zero.
kernel void moe_pad_rows(device const bfloat *input [[buffer(0)]],
                         device bfloat *padded [[buffer(1)]],
                         device const uint *tile_count [[buffer(2)]],
                         constant MoePadRowsParams &params [[buffer(3)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint thread_index [[thread_index_in_threadgroup]]) {
  const uint column = group.x * 256 + thread_index;
  if (column >= params.input_size)
    return;
  const uint blocks = (params.rows + params.tile_rows - 1) / params.tile_rows;
  const uint row = (blocks - 1) * params.tile_rows + group.y;
  const ulong tiles = ulong(*tile_count) * params.tile_rows;
  device const bfloat *source = input +
      (params.input_region ? tiles * params.input_region : 0ul);
  padded[ulong(group.y) * params.input_size + column] =
      row < params.rows
          ? source[ulong(row) * params.input_size + column]
          : bfloat(0.0f);
}

// Copies each grouped row's input so every expert tile is a dense matrix,
// over the rows its matmul reads (moe_matmul_rows): padding rows among them
// are zero and their outputs are never read.
kernel void moe_gather_rows(device const bfloat *input [[buffer(0)]],
                            device const uint *grouped_routes [[buffer(1)]],
                            device const MoeTileDescriptor *tiles [[buffer(2)]],
                            device const uint *tile_count [[buffer(3)]],
                            device bfloat *grouped_input [[buffer(4)]],
                            constant MoeGatherParams &params [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count)
    return;
  uint column = group.y * 256 + thread_index;
  // The host grids 256-column blocks (ceiling, so a hidden width that is not
  // a multiple of 256 — the ungated shapes' — leaves a ragged last block.
  if (column >= params.input_size)
    return;
  const uint rows = moe_matmul_rows(tiles[group.x].rows, params.tile_rows);
  for (uint local = 0; local < rows; ++local) {
    uint row = group.x * params.tile_rows + local;
    uint route = grouped_routes[row];
    grouped_input[ulong(row) * params.input_size + column] =
        route == ~0u
            ? bfloat(0.0f)
            : input[ulong(route / params.routes_per_row) * params.input_size +
                    column];
  }
}

// The affine decode gather stages only the rows the expert tile's store
// covers (moe_gather_rows), so a one- or two-route expert tile does not pay
// the full eight-row activation write. Skipped rows stay unwritten; the
// expert kernels read them as padding and combine ignores their outputs.
kernel void moe_gather_rows_small(device const bfloat *input [[buffer(0)]],
                                  device const uint *grouped_routes [[buffer(1)]],
                                  device const MoeTileDescriptor *tiles [[buffer(2)]],
                                  device const uint *tile_count [[buffer(3)]],
                                  device bfloat *grouped_input [[buffer(4)]],
                                  constant MoeGatherParams &params [[buffer(5)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count)
    return;
  uint column = group.y * 256 + thread_index;
  const uint rows = moe_gather_rows(tiles[group.x].rows);
  for (uint local = 0; local < rows; ++local) {
    uint row = group.x * params.tile_rows + local;
    uint route = grouped_routes[row];
    grouped_input[ulong(row) * params.input_size + column] =
        route == ~0u
            ? bfloat(0.0f)
            : input[ulong(route / params.routes_per_row) * params.input_size +
                    column];
  }
}

// The GGUF indirect gate/up plans' gather: column tiles resolve their few
// live rows through grouped_routes in the expert kernel instead, so no
// grouped-input rows are materialized for them. Staged tiles copy their live
// rows alone. Their matmul rows are independent, so padding never contributes
// to a live row's output; only live-row stores are consumed downstream.
kernel void moe_gather_rows_gguf_sparse(device const bfloat *input [[buffer(0)]],
                                        device const uint *grouped_routes [[buffer(1)]],
                                        device const MoeTileDescriptor *tiles [[buffer(2)]],
                                        device const uint *tile_count [[buffer(3)]],
                                        device bfloat *grouped_input [[buffer(4)]],
                                        constant MoeGatherParams &params [[buffer(5)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count || moe_column_tile(tiles, group.x))
    return;
  uint column = group.y * 256 + thread_index;
  if (column >= params.input_size)
    return;
  const uint rows = tiles[group.x].rows;
  for (uint local = 0; local < rows; ++local) {
    const uint row = group.x * params.tile_rows + local;
    grouped_input[ulong(row) * params.input_size + column] =
        input[ulong(grouped_routes[row] / params.routes_per_row) *
                  params.input_size +
              column];
  }
}

// The same gather, additionally emitting the pre-packed activation form
// (kernels/common/gguf_mxfp4p_tile.h's layout, the mxfp4p decode tiles' A
// operand): the bf16 rows staged segments still read, a slot-permuted fp16
// image of every group — column c is slot c & 31 of group c >> 5 and holds
// input element 16 * ((s >> 2) & 1) + 4 * (s >> 3) + (s & 3), scaled by the
// group's 2^-e exactly as gguf_pack_half writes it — and the per-(row,
// group) exponent bytes, one simdgroup covering one (row, group). The
// packed expert tile (moe_expert_gguf_*_p, kernels/shared/moe_gguf.metal)
// picks per segment between the two planes, so a mixed-format model gathers
// both for the price of the extra column write.
kernel void moe_gather_packed(device const bfloat *input [[buffer(0)]],
                              device const uint *grouped_routes [[buffer(1)]],
                              device const MoeTileDescriptor *tiles [[buffer(2)]],
                              device const uint *tile_count [[buffer(3)]],
                              device bfloat *grouped_input [[buffer(4)]],
                              device half *packed [[buffer(5)]],
                              device uchar *exponents [[buffer(6)]],
                              constant MoeGatherParams &params [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count)
    return;
  const uint column = group.y * 256 + thread_index;
  // Same ragged last block as moe_gather_rows for hidden widths that are
  // not a multiple of 256.
  if (column >= params.input_size)
    return;
  const uint s = column & 31, g = column >> 5;
  const uint slot = g * 32 + 16 * ((s >> 2) & 1) + 4 * (s >> 3) + (s & 3);
  const uint groups = params.input_size / 32;
  const uint rows = moe_matmul_rows(tiles[group.x].rows, params.tile_rows);
  for (uint local = 0; local < rows; ++local) {
    const uint row = group.x * params.tile_rows + local;
    const uint route = grouped_routes[row];
    device const bfloat *source =
        route == ~0u
            ? nullptr
            : input + ulong(route / params.routes_per_row) * params.input_size;
    const float a = float(source ? source[slot] : bfloat(0.0f));
    grouped_input[ulong(row) * params.input_size + column] =
        source ? source[column] : bfloat(0.0f);
    const float m = simd_max(fabs(a));
    // floor(log2(m)) is the biased exponent minus 127 for every normal m;
    // subnormals keep the transcendental path.
    const int e =
        m > 30720.0f || (m > 0.0f && m < 6.1e-5f)
            ? clamp((m >= 1.17549435e-38f
                         ? int(as_type<uint>(m) >> 23) - 127
                         : int(floor(log2(m)))) -
                        14,
                    -100, 100)
            : 0;
    packed[ulong(row) * params.input_size + column] =
        half(a * as_type<float>(uint(127 - e) << 23));
    if (s == 0)
      exponents[ulong(row) * groups + g] = uchar(127 + e);
  }
}

// The grouped rows as Table16 tiles (kernels/common/gguf_sgmatrix.h), the
// input of the Apple9 GGUF register expert tile. Threadgroup (tile, part)
// writes the four 64-input spans [4 part, 4 part + 4) of an 8-row tile, one
// simdgroup per row: 8 us per 35B decode layer at one lane on the 40-core M3
// Max and 14 us at four, against 15 and 44 us for a threadgroup per span pair
// (most of a decode dispatch's tiles are past the tile count) and 19 and 23 us
// for one per tile. The gather reads each grouped row's route like
// moe_gather_rows (padding rows are zero); the prepare reads grouped rows (the
// down pass's intermediate). Grid (tiles, width / 256), 256 threads.
template <class Source>
inline void moe_table16_tile(Source source, device bfloat *table,
                             device float *sums, uint width, uint2 group,
                             uint simd_lane, uint simd_group) {
  for (uint span = group.y * 4; span < group.y * 4 + 4; ++span) {
    const bfloat2 values = source(simd_group, span * 64 + 2 * simd_lane);
    gguf_sg::write_input(table + ulong(group.x) * width * 8,
                       sums + ulong(group.x) * table16_sums_per_tile(width),
                       width, span, simd_group, simd_lane, values.x, values.y);
  }
}

kernel void moe_gather_table16(device const bfloat *input [[buffer(0)]],
                               device const uint *grouped_routes [[buffer(1)]],
                               device const uint *tile_count [[buffer(2)]],
                               device bfloat *table [[buffer(3)]],
                               device float *sums [[buffer(4)]],
                               constant MoeGatherParams &params [[buffer(5)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (group.x >= *tile_count)
    return;
  moe_table16_tile(
      [&](uint row, uint k) {
        const uint route = grouped_routes[group.x * 8 + row];
        return route == ~0u
                   ? bfloat2(bfloat(0.0f))
                   : *reinterpret_cast<device const bfloat2 *>(
                         input + ulong(route / params.routes_per_row) *
                                     params.input_size + k);
      },
      table, sums, params.input_size, group, simd_lane, simd_group);
}

kernel void moe_prepare_table16(device const bfloat *rows [[buffer(0)]],
                                device const uint *tile_count [[buffer(1)]],
                                device bfloat *table [[buffer(2)]],
                                device float *sums [[buffer(3)]],
                                constant uint &width [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint simd_lane [[thread_index_in_simdgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (group.x >= *tile_count)
    return;
  moe_table16_tile(
      [&](uint row, uint k) {
        return *reinterpret_cast<device const bfloat2 *>(
            rows + (ulong(group.x) * 8 + row) * width + k);
      },
      table, sums, width, group, simd_lane, simd_group);
}

// Compact hit/miss form of the down input's Table16 conversion. Unlike the
// resident prepare above, group.x is one exact 64-input span and group.y the
// compact launch row; tile_indices maps it back to the grouping tile whose
// rows and output table keep their original positions. Converting only the
// repetition's tiles is required, not just cheaper: groupedInput still holds
// the bf16 gate/up input of tiles a later miss repetition has not run yet.
// `width` must be a multiple of 64, which the host checks before selecting
// the register-matrix down pass. Grid (width / 64, maximum tiles), 256
// threads; threadgroups past the compact count exit.
kernel void moe_prepare_table16_indexed(device const bfloat *rows [[buffer(0)]],
                                        device const uint *tile_count [[buffer(1)]],
                                        device const uint *tile_indices [[buffer(2)]],
                                        device bfloat *table [[buffer(3)]],
                                        device float *sums [[buffer(4)]],
                                        constant uint &width [[buffer(5)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint simd_lane [[thread_index_in_simdgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= *tile_count)
    return;
  const uint tile_row = tile_indices[group.y];
  const uint span = group.x;
  const uint row = simd_group;
  const uint k = span * 64 + 2 * simd_lane;
  const bfloat2 values = *reinterpret_cast<device const bfloat2 *>(
      rows + (ulong(tile_row) * 8 + row) * width + k);
  gguf_sg::write_input(table + ulong(tile_row) * width * 8,
                       sums + ulong(tile_row) * table16_sums_per_tile(width),
                       width, span, row, simd_lane, values.x, values.y);
}

// One expert tile: 8 grouped rows times TileN output columns, read through
// the same Q4 tile as the dense projections. The expert's weights stream once
// per tile instead of once per route. Decode plans run this fused gate/up
// tile; prefill plans run the split N256 passes in prefill/moe.metal. The
// threadgroup is Simdgroups * 32 threads.
template <bool GateUp, ushort TileN = 128, ushort Simdgroups = 8>
inline void moe_expert_tile(device bfloat *grouped_input,
                            device const MoeTileDescriptor *tiles,
                            device const uint *tile_count,
                            device uchar *packed_0, device uchar *packed_1,
                            device uchar *shared_0, device uchar *shared_1,
                            device bfloat *output,
                            constant MoeExpertParams &params, uint2 group,
                            threadgroup float *input_sums, uint simd_lane,
                            uint simd_group) {
  if (group.y >= *tile_count)
    return;
  const uint expert = tiles[group.y].expert;
  const MoeQ4Slab slab_0 =
      moe_q4_slab(packed_0, shared_0, expert, params.experts,
                  params.expert_stride_bytes_0, params.output_size,
                  params.input_size);
  MoeQ4Slab slab_1 = slab_0;
  if constexpr (GateUp) {
    slab_1 = moe_q4_slab(packed_1, shared_1, expert, params.experts,
                         params.expert_stride_bytes_1, params.output_size,
                         params.input_size);
  }
  device bfloat *input = grouped_input + ulong(group.y) * 8 * params.input_size;
  device bfloat *tile_output = output + ulong(group.y) * 8 * params.output_size;
  q4_mpp_tile_live<8, TileN, GateUp, false, false, Simdgroups>(
      input, slab_0.weights, slab_0.scales, slab_0.biases, tile_output,
      slab_1.weights, slab_1.scales, slab_1.biases, tile_output,
      params.output_size, params.input_size, input_sums,
      moe_gather_rows(tiles[group.y].rows), group.x * TileN, simd_lane,
      simd_group);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_expert_gate_up_q4_m8(
    device bfloat *grouped_input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]],
    device uchar *gate_packed [[buffer(3)]],
    device uchar *up_packed [[buffer(4)]],
    device uchar *shared_gate [[buffer(5)]],
    device uchar *shared_up [[buffer(6)]],
    device bfloat *output [[buffer(7)]],
    constant MoeExpertParams &params [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float input_sums[64];
  moe_expert_tile<true>(grouped_input, tiles, tile_count, gate_packed,
                        up_packed, shared_gate, shared_up, output,
                        params, moe_expert_group(params, group), input_sums,
                        simd_lane, simd_group);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_expert_down_q4_m8(
    device bfloat *grouped_input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]],
    device uchar *down_packed [[buffer(3)]],
    device uchar *shared_down [[buffer(4)]],
    device bfloat *output [[buffer(5)]],
    constant MoeExpertParams &params [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float input_sums[64];
  moe_expert_tile<false>(grouped_input, tiles, tile_count, down_packed,
                         down_packed, shared_down, shared_down, output,
                         params, moe_expert_group(params, group), input_sums,
                         simd_lane, simd_group);
}

// Four-simdgroup 8-row tiles for Apple9 decode plans: gate/up at N128 and
// down at N256, 128 threads per threadgroup, the same buffers as the m8
// kernels above and a {output_size / TileN, tiles} grid. Which devices run
// them, and the measurements behind that, is ops::moeDecodeSimdgroups
// (runtime/ops/MoE.hpp). Every output element sums its quant groups in the
// same order at either width or simdgroup count, so the outputs are
// bit-identical to the tiles above.
[[max_total_threads_per_threadgroup(128)]]
kernel void moe_expert_gate_up_q4_m8_n128_sg4(
    device bfloat *grouped_input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]],
    device uchar *gate_packed [[buffer(3)]],
    device uchar *up_packed [[buffer(4)]],
    device uchar *shared_gate [[buffer(5)]],
    device uchar *shared_up [[buffer(6)]],
    device bfloat *output [[buffer(7)]],
    constant MoeExpertParams &params [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float input_sums[64];
  moe_expert_tile<true, 128, 4>(grouped_input, tiles, tile_count,
                                gate_packed, up_packed, shared_gate,
                                shared_up, output,
                                params, moe_expert_group(params, group),
                                input_sums, simd_lane, simd_group);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void moe_expert_down_q4_m8_n256_sg4(
    device bfloat *grouped_input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]],
    device uchar *down_packed [[buffer(3)]],
    device uchar *shared_down [[buffer(4)]],
    device bfloat *output [[buffer(5)]],
    constant MoeExpertParams &params [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float input_sums[64];
  moe_expert_tile<false, 256, 4>(grouped_input, tiles, tile_count,
                                 down_packed, down_packed, shared_down,
                                 shared_down, output,
                                 params, moe_expert_group(params, group),
                                 input_sums, simd_lane, simd_group);
}

// The indirect decode gate/up (RICHENGINE_MOE_INDIRECT): tile row r reads
// input row grouped_routes[tile_row * 8 + r] / routes_per_row through the
// staged 8 x 256 block (q4_mpp_tile_sums_indirect), so the plan skips the
// gather's grouped-input materialization. ~0u padding rows stage zeros and
// only the live rows store — the gather + q4_mpp_tile_live pair's result.
// input_size must be a multiple of 256 for the staging block; the host keeps
// the gather otherwise. The down pass is unchanged: its input is the
// intermediate this pass writes.
template <ushort TileN, ushort Simdgroups>
inline void moe_expert_gate_up_indirect(
    device const bfloat *input, device const uint *grouped_routes,
    device const MoeTileDescriptor *tiles, device const uint *tile_count,
    device uchar *gate_packed, device uchar *up_packed,
    device uchar *shared_gate, device uchar *shared_up,
    device bfloat *output, constant MoeExpertParams &params, uint2 group,
    threadgroup bfloat *staged, threadgroup float *input_sums,
    uint simd_lane, uint simd_group) {
  const uint2 g = moe_expert_group(params, group);
  if (g.y >= *tile_count)
    return;
  const MoeTileDescriptor tile = tiles[g.y];
  const MoeQ4Slab gate =
      moe_q4_slab(gate_packed, shared_gate, tile.expert, params.experts,
                  params.expert_stride_bytes_0, params.output_size,
                  params.input_size);
  const MoeQ4Slab up =
      moe_q4_slab(up_packed, shared_up, tile.expert, params.experts,
                  params.expert_stride_bytes_1, params.output_size,
                  params.input_size);
  const uint live = moe_gather_rows(tile.rows);
  device bfloat *tile_output = output + ulong(g.y) * 8 * params.output_size;
  q4_mpp_tile_sums_indirect<8, TileN, true, Simdgroups>(
      input, grouped_routes + ulong(g.y) * 8, params.reserved0,
      params.input_size, gate.weights, gate.scales, gate.biases, up.weights,
      up.scales, up.biases, staged, input_sums, g.x * TileN, simd_lane,
      simd_group, Simdgroups * 32,
      [&](thread auto &accumulated_0, thread auto &accumulated_1,
          Q4Traversal traversal) __attribute__((always_inline)) {
        q4_visit(accumulated_0, traversal, [&](ushort i) {
          auto index = accumulated_0.get_multidimensional_index(i);
          if (uint(index[1]) >= live)
            return;
          const uint output_index =
              index[1] * params.output_size + g.x * TileN + index[0];
          q4_store_output<true, false, false>(
              accumulated_0, accumulated_1, i, tile_output, tile_output,
              output_index);
        });
      });
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_expert_gate_up_q4_m8_indirect(
    device const bfloat *input [[buffer(0)]],
    device const uint *grouped_routes [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]],
    device const uint *tile_count [[buffer(3)]],
    device uchar *gate_packed [[buffer(4)]],
    device uchar *up_packed [[buffer(5)]],
    device uchar *shared_gate [[buffer(6)]],
    device uchar *shared_up [[buffer(7)]],
    device bfloat *output [[buffer(8)]],
    constant MoeExpertParams &params [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat staged[8 * 256];
  threadgroup float input_sums[64];
  moe_expert_gate_up_indirect<128, 8>(input, grouped_routes, tiles, tile_count,
                                      gate_packed, up_packed, shared_gate,
                                      shared_up, output, params, group, staged,
                                      input_sums, simd_lane, simd_group);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void moe_expert_gate_up_q4_m8_n128_sg4_indirect(
    device const bfloat *input [[buffer(0)]],
    device const uint *grouped_routes [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]],
    device const uint *tile_count [[buffer(3)]],
    device uchar *gate_packed [[buffer(4)]],
    device uchar *up_packed [[buffer(5)]],
    device uchar *shared_gate [[buffer(6)]],
    device uchar *shared_up [[buffer(7)]],
    device bfloat *output [[buffer(8)]],
    constant MoeExpertParams &params [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat staged[8 * 256];
  threadgroup float input_sums[64];
  moe_expert_gate_up_indirect<128, 4>(input, grouped_routes, tiles, tile_count,
                                      gate_packed, up_packed, shared_gate,
                                      shared_up, output, params, group, staged,
                                      input_sums, simd_lane, simd_group);
}

// The shared expert off the tiled route loop (RICHENGINE_MOE_SHARED_DENSE):
// one dense Rows-row tile per lane block streams the slab once — the grouped
// path's ceil(rows/tile_rows) tiles each streamed it in full. No tile
// descriptors are involved: the grouping (params.shared == 2) aimed each
// row's shared route at the grouped row *tile_count * tile_rows + row, where
// the gate/up pass writes the intermediate rows and the down pass reads them
// into the output moe_combine gathers. The row set is the step's rows
// verbatim — dead rows included, their outputs unread.
template <bool GateUp, ushort Rows, ushort TileN, ushort Simdgroups>
inline void moe_shared_tile(device bfloat *input, device const uint *tile_count,
                            device uchar *weights_0, device uchar *weights_1,
                            device bfloat *output,
                            constant MoeSharedParams &params, uint2 group,
                            threadgroup float *input_sums, uint simd_lane,
                            uint simd_group) {
  const uint row = group.y * Rows;
  if (row >= params.rows)
    return;
  const uint base = *tile_count * params.tile_rows;
  // The gate/up pass reads the step's plain rows; the down pass reads the
  // intermediates the gate/up pass parked in the shared region.
  const uint in_row = GateUp ? row : base + row;
  const ulong elements = ulong(params.output_size) * params.input_size;
  device bfloat *out = output + ulong(base + row) * params.output_size;
  q4_mpp_tile<Rows, TileN, GateUp, false, false, Simdgroups>(
      input + ulong(in_row) * params.input_size, weights_0,
      reinterpret_cast<device bfloat *>(weights_0 + elements / 2),
      reinterpret_cast<device bfloat *>(weights_0 + elements / 2 +
                                       elements / 32),
      out, weights_1,
      reinterpret_cast<device bfloat *>(weights_1 + elements / 2),
      reinterpret_cast<device bfloat *>(weights_1 + elements / 2 +
                                       elements / 32),
      out, params.output_size, params.input_size, input_sums,
      group.x * TileN, simd_lane, simd_group);
}

#define MOE_SHARED_KERNELS(Tag, Rows, TileNGateUp, TileNDown, Simdgroups)     \
  [[max_total_threads_per_threadgroup((Simdgroups) * 32)]]                    \
  kernel void moe_shared_gate_up_q4_##Tag(                                    \
      device bfloat *input [[buffer(0)]],                                   \
      device const uint *tile_count [[buffer(1)]],                          \
      device uchar *shared_gate [[buffer(2)]],                              \
      device uchar *shared_up [[buffer(3)]],                                \
      device bfloat *output [[buffer(4)]],                                  \
      constant MoeSharedParams &params [[buffer(5)]],                       \
      uint2 group [[threadgroup_position_in_grid]],                         \
      uint simd_lane [[thread_index_in_simdgroup]],                         \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                 \
    threadgroup float input_sums[Rows * 8];                                 \
    moe_shared_tile<true, Rows, TileNGateUp, Simdgroups>(                   \
        input, tile_count, shared_gate, shared_up, output, params, group,   \
        input_sums, simd_lane, simd_group);                                 \
  }                                                                         \
  [[max_total_threads_per_threadgroup((Simdgroups) * 32)]]                    \
  kernel void moe_shared_down_q4_##Tag(                                     \
      device bfloat *input [[buffer(0)]],                                   \
      device const uint *tile_count [[buffer(1)]],                          \
      device uchar *shared_down [[buffer(2)]],                              \
      device bfloat *output [[buffer(3)]],                                  \
      constant MoeSharedParams &params [[buffer(4)]],                       \
      uint2 group [[threadgroup_position_in_grid]],                         \
      uint simd_lane [[thread_index_in_simdgroup]],                         \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                 \
    threadgroup float input_sums[Rows * 8];                                 \
    moe_shared_tile<false, Rows, TileNDown, Simdgroups>(                    \
        input, tile_count, shared_down, shared_down, output, params, group, \
        input_sums, simd_lane, simd_group);                                 \
  }

MOE_SHARED_KERNELS(m8, 8, 128, 128, 8)
MOE_SHARED_KERNELS(m16, 16, 128, 128, 8)
MOE_SHARED_KERNELS(m8_sg4, 8, 128, 256, 4)
MOE_SHARED_KERNELS(m16_sg4, 16, 128, 256, 4)

kernel void moe_combine(
    device const bfloat *expert_output [[buffer(0)]],
    device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]],
    device const bfloat *residual [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant MoeCombineParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  uint row = group.x;
  uint dimension = group.y * 256 + thread_index;
  if (row >= params.rows || dimension >= params.hidden_size)
    return;
  float value = float(residual[ulong(row) * params.hidden_size + dimension]);
  ulong route = ulong(row) * params.routes_per_row;
  for (uint slot = 0; slot < params.routes_per_row; ++slot) {
    // moe_group_routes_verified keeps a dead row's routes out of the tiles;
    // its route rows read ~0u.
    const uint grouped = route_rows[route + slot];
    if (grouped == ~0u)
      continue;
    value += routing_weights[route + slot] *
             float(expert_output[ulong(grouped) * params.hidden_size +
                                 dimension]);
  }
  output[ulong(row) * params.hidden_size + dimension] = bfloat(value);
}
