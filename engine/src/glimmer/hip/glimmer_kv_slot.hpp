#pragma once

#if defined(__HIPCC__) || defined(__HIP__)
#define GLIMMER_KV_HD __host__ __device__ __forceinline__
#else
#define GLIMMER_KV_HD inline
#endif

// Negative global capacity selects the pinned 64-token sink followed by the
// 2048-token recent ring. The native compressed KV stream uses this sentinel.
GLIMMER_KV_HD constexpr int glimmer_global_store_slot(int pos, int cap) {
  return cap < 0 && pos >= 64 ? 64 + ((pos - 64) & 2047) : pos;
}

// Negative return means skip the write. The compressed layout owns the whole
// sink and ring, so only a linear global cache needs an upper bound check.
GLIMMER_KV_HD constexpr int glimmer_tree_store_slot(int pos, int is_swa, int cap) {
  if (is_swa) return cap > 0 ? pos % cap : -1;
  return cap >= 0 && pos >= cap ? -1 : glimmer_global_store_slot(pos, cap);
}

#undef GLIMMER_KV_HD
