// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2026 The Eigen Authors
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TENSOR_TENSOR_TRANSPOSE_H
#define EIGEN_TENSOR_TENSOR_TRANSPOSE_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

// Host-CPU device gate for the raw-buffer TensorShufflingOp fast path.
template <typename Device>
struct is_cpu_shuffle_device : std::false_type {};

template <>
struct is_cpu_shuffle_device<DefaultDevice> : std::true_type {};

#if !defined(EIGEN_GPU_COMPILE_PHASE) && !defined(__SYCL_DEVICE_ONLY__)

inline bool transpose_buffers_overlap(const void* a, const void* b, size_t bytes) {
  if (bytes == 0) return false;
  const char* pa = static_cast<const char*>(a);
  const char* pb = static_cast<const char*>(b);
  std::less<const char*> ptr_lt;
  return ptr_lt(pa, pb + bytes) && ptr_lt(pb, pa + bytes);
}

template <typename Scalar, typename Index>
EIGEN_STRONG_INLINE void transpose_copy_contiguous(Scalar* dst, const Scalar* src, Index count) {
  EIGEN_IF_CONSTEXPR (std::is_trivially_copyable<Scalar>::value) {
    if (count > 0) {
      std::memcpy(static_cast<void*>(dst), static_cast<const void*>(src), static_cast<size_t>(count) * sizeof(Scalar));
    }
  } else {
    for (Index i = 0; i < count; ++i) {
      dst[i] = src[i];
    }
  }
}

// Canonicalized representation of an N-D tensor permutation in RowMajor order.
// Size-1 dimensions are dropped and adjacent dimensions with consecutive
// permutation indices are coalesced into single dimensions. Any remaining
// non-trivial permutation reduces to a 2D transpose over (dst_cols, src_cols)
// blocks of `word_elems` contiguous scalars inside optional outer loops.
template <int NumDims, typename Index>
struct TensorTransposePlan {
  static constexpr int kMaxDims = NumDims > 0 ? NumDims : 1;

  enum class Kind { kEmpty, kScalar, kContiguous1D, kTranspose2D };

  struct OuterAxis {
    Index dim = 1;
    Index in_stride = 0;
    Index out_stride = 0;
    Index in_span = 0;
    Index out_span = 0;
  };

  Kind kind = Kind::kEmpty;
  Index total_size = 0;

  // For kTranspose2D: dst[c * dst_row_stride + r] = src[r * src_row_stride + c]
  // where each element is `word_elems` contiguous scalars.
  Index word_elems = 1;
  Index dst_cols = 0;
  Index src_cols = 0;
  Index src_row_stride = 0;
  Index dst_row_stride = 0;

  // Output axes strictly outer to src_cols's output axis (contiguous output slabs).
  int num_above_b = 0;
  Index total_above_b = 1;
  array<OuterAxis, kMaxDims> above_b;

  // Output axes between src_cols's output axis and the innermost output axis.
  int num_below_b = 0;
  Index total_below_b = 1;
  array<OuterAxis, kMaxDims> below_b;

  template <typename InDimensions>
  void build(const InDimensions& in_dims, const array<int, NumDims>& shuffle, int layout) {
    buildImpl(in_dims, shuffle, layout, bool_constant<(NumDims > 0)>());
  }

 private:
  template <typename InDimensions>
  void buildImpl(const InDimensions&, const array<int, NumDims>&, int, std::false_type) {
    kind = Kind::kScalar;
    total_size = 1;
  }

  template <typename InDimensions>
  void buildImpl(const InDimensions& in_dims, const array<int, NumDims>& shuffle, int layout, std::true_type) {
    // Normalize to RowMajor dimension/permutation order.
    array<Index, kMaxDims> rm_dims;
    array<int, kMaxDims> rm_perm;
    for (int i = 0; i < NumDims; ++i) {
      if (layout == static_cast<int>(RowMajor)) {
        rm_dims[i] = in_dims[i];
        rm_perm[i] = shuffle[i];
      } else {
        rm_dims[i] = in_dims[kMaxDims - 1 - i];
        rm_perm[i] = (kMaxDims - 1) - shuffle[kMaxDims - 1 - i];
      }
      if (rm_dims[i] == 0) {
        kind = Kind::kEmpty;
        total_size = 0;
        return;
      }
    }

    // Drop size-1 dimensions while preserving relative input axis order.
    array<int, kMaxDims> in_remap;
    array<Index, kMaxDims> compact_dims;
    int num_compact = 0;
    for (int i = 0; i < kMaxDims; ++i) {
      if (rm_dims[i] > 1) {
        in_remap[i] = num_compact;
        compact_dims[num_compact++] = rm_dims[i];
      } else {
        in_remap[i] = -1;
      }
    }
    if (num_compact == 0) {
      kind = Kind::kScalar;
      total_size = 1;
      return;
    }

    array<int, kMaxDims> compact_perm;
    int p_idx = 0;
    for (int i = 0; i < kMaxDims; ++i) {
      eigen_assert(rm_perm[i] >= 0 && rm_perm[i] < kMaxDims && "shuffle must be a permutation");
      const int mapped = in_remap[rm_perm[i]];
      if (mapped >= 0) {
        compact_perm[p_idx++] = mapped;
      }
    }
    eigen_assert(p_idx == num_compact && "shuffle must be a permutation");

    // Coalesce adjacent output axes whose input axes are consecutive.
    array<Index, kMaxDims> group_dims;
    array<int, kMaxDims> group_in_start;
    int rank = 0;
    group_in_start[0] = compact_perm[0];
    group_dims[0] = compact_dims[compact_perm[0]];
    for (int i = 1; i < num_compact; ++i) {
      if (compact_perm[i] == compact_perm[i - 1] + 1) {
        group_dims[rank] *= compact_dims[compact_perm[i]];
      } else {
        ++rank;
        group_in_start[rank] = compact_perm[i];
        group_dims[rank] = compact_dims[compact_perm[i]];
      }
    }
    ++rank;

    if (rank == 1) {
      kind = Kind::kContiguous1D;
      total_size = group_dims[0];
      return;
    }

    // Re-index coalesced groups into dense input order [0 .. rank - 1].
    array<int, kMaxDims> sorted_pos;
    for (int i = 0; i < rank; ++i) sorted_pos[i] = i;
    for (int i = 1; i < rank; ++i) {
      int key = sorted_pos[i];
      int j = i - 1;
      while (j >= 0 && group_in_start[sorted_pos[j]] > group_in_start[key]) {
        sorted_pos[j + 1] = sorted_pos[j];
        --j;
      }
      sorted_pos[j + 1] = key;
    }

    array<Index, kMaxDims> dims;
    array<int, kMaxDims> perm;
    for (int in_ax = 0; in_ax < rank; ++in_ax) {
      const int out_ax = sorted_pos[in_ax];
      dims[in_ax] = group_dims[out_ax];
      perm[out_ax] = in_ax;
    }

    array<Index, kMaxDims> in_strides;
    array<Index, kMaxDims> out_strides;
    in_strides[rank - 1] = 1;
    out_strides[rank - 1] = 1;
    for (int i = rank - 2; i >= 0; --i) {
      in_strides[i] = in_strides[i + 1] * dims[i + 1];
      out_strides[i] = out_strides[i + 1] * dims[perm[i + 1]];
    }
    total_size = in_strides[0] * dims[0];

    // If the innermost coalesced dimension is unshuffled, treat it as an atomic
    // word of `word_elems` contiguous scalars and transpose the remaining dims.
    int eff_rank = rank;
    word_elems = 1;
    if (perm[rank - 1] == rank - 1) {
      word_elems = dims[rank - 1];
      eff_rank = rank - 1;
    }

    kind = Kind::kTranspose2D;
    const int a_in_axis = perm[eff_rank - 1];
    dst_cols = dims[a_in_axis];
    src_row_stride = in_strides[a_in_axis];

    int b_out_axis = -1;
    for (int i = 0; i < eff_rank - 1; ++i) {
      if (perm[i] == eff_rank - 1) {
        b_out_axis = i;
        break;
      }
    }
    src_cols = dims[eff_rank - 1];
    eigen_assert(b_out_axis >= 0 && "shuffle must be a permutation");
    dst_row_stride = out_strides[b_out_axis];

    num_above_b = 0;
    total_above_b = 1;
    for (int i = 0; i < b_out_axis; ++i) {
      OuterAxis& ax = above_b[num_above_b];
      ax.dim = dims[perm[i]];
      ax.in_stride = in_strides[perm[i]];
      ax.out_stride = out_strides[i];
      ax.in_span = ax.in_stride * (ax.dim - 1);
      ax.out_span = ax.out_stride * (ax.dim - 1);
      total_above_b *= ax.dim;
      ++num_above_b;
    }

    num_below_b = 0;
    total_below_b = 1;
    for (int i = b_out_axis + 1; i < eff_rank - 1; ++i) {
      OuterAxis& ax = below_b[num_below_b];
      ax.dim = dims[perm[i]];
      ax.in_stride = in_strides[perm[i]];
      ax.out_stride = out_strides[i];
      ax.in_span = ax.in_stride * (ax.dim - 1);
      ax.out_span = ax.out_stride * (ax.dim - 1);
      total_below_b *= ax.dim;
      ++num_below_b;
    }
  }
};

// Small-channel interleave: dst[c * dst_row_stride + r] = src[r * src_row_stride + c]
// for fixed small `K = dst_cols` in {2, 3, 4}.
template <int K, typename Scalar, typename Index>
EIGEN_DONT_INLINE void transpose_interleave_scalar(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                                   Scalar* EIGEN_RESTRICT dst, Index dst_row_stride, Index src_cols) {
  if (dst_row_stride == K) {
    const Scalar* r0 = src;
    const Scalar* r1 = src + src_row_stride;
    const Scalar* r2 = (K >= 3) ? src + 2 * src_row_stride : nullptr;
    const Scalar* r3 = (K >= 4) ? src + 3 * src_row_stride : nullptr;
    for (Index c = 0; c < src_cols; ++c) {
      dst[K * c + 0] = r0[c];
      dst[K * c + 1] = r1[c];
      EIGEN_IF_CONSTEXPR (K >= 3) dst[K * c + 2] = r2[c];
      EIGEN_IF_CONSTEXPR (K >= 4) dst[K * c + 3] = r3[c];
    }
  } else {
    const Scalar* r0 = src;
    const Scalar* r1 = src + src_row_stride;
    const Scalar* r2 = (K >= 3) ? src + 2 * src_row_stride : nullptr;
    const Scalar* r3 = (K >= 4) ? src + 3 * src_row_stride : nullptr;
    for (Index c = 0; c < src_cols; ++c) {
      Scalar* out = dst + c * dst_row_stride;
      out[0] = r0[c];
      out[1] = r1[c];
      EIGEN_IF_CONSTEXPR (K >= 3) out[2] = r2[c];
      EIGEN_IF_CONSTEXPR (K >= 4) out[3] = r3[c];
    }
  }
}

// Small-channel deinterleave: dst[c * dst_row_stride + r] = src[r * src_row_stride + c]
// for fixed small `K = src_cols` in {2, 3, 4}.
template <int K, typename Scalar, typename Index>
EIGEN_DONT_INLINE void transpose_deinterleave_scalar(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                                     Scalar* EIGEN_RESTRICT dst, Index dst_row_stride, Index dst_cols) {
  Scalar* d0 = dst;
  Scalar* d1 = dst + dst_row_stride;
  Scalar* d2 = (K >= 3) ? dst + 2 * dst_row_stride : nullptr;
  Scalar* d3 = (K >= 4) ? dst + 3 * dst_row_stride : nullptr;
  if (src_row_stride == K) {
    for (Index r = 0; r < dst_cols; ++r) {
      const Scalar* in = src + r * K;
      d0[r] = in[0];
      d1[r] = in[1];
      EIGEN_IF_CONSTEXPR (K >= 3) d2[r] = in[2];
      EIGEN_IF_CONSTEXPR (K >= 4) d3[r] = in[3];
    }
  } else {
    for (Index r = 0; r < dst_cols; ++r) {
      const Scalar* in = src + r * src_row_stride;
      d0[r] = in[0];
      d1[r] = in[1];
      EIGEN_IF_CONSTEXPR (K >= 3) d2[r] = in[2];
      EIGEN_IF_CONSTEXPR (K >= 4) d3[r] = in[3];
    }
  }
}

// Element of kBytes bytes that is moved as a unit, such as a fused word of consecutive scalars.
template <size_t kBytes>
struct TransposeWord {
  unsigned char bytes[kBytes];
};

// The scalar of the packets that move a Scalar in a tile; void for none. The packets must specialize
// ptranspose(PacketBlock<Packet, N>&): the generic fallback in GenericPacketMath.h is a no-op. A tile only moves bits,
// so the element width selects the packets where ploadu and pstoreu may alias any type and take any byte address.
// Elsewhere a Scalar needs packets of its own.
template <typename Scalar, size_t kBytes = sizeof(Scalar)>
struct transpose_packet_scalar {
  using type = void;
};
#if defined(EIGEN_VECTORIZE_SSE2)
template <typename Scalar>
struct transpose_packet_scalar<Scalar, 4> {
  using type = float;
};
template <typename Scalar>
struct transpose_packet_scalar<Scalar, 8> {
  using type = double;
};
#if defined(EIGEN_VECTORIZE_AVX)
template <typename Scalar>
struct transpose_packet_scalar<Scalar, 16> {
  using type = std::complex<double>;
};
#endif
#elif EIGEN_ARCH_ARM64 && (defined(EIGEN_VECTORIZE_NEON) || defined(EIGEN_VECTORIZE_SME))
template <typename Scalar>
struct transpose_packet_scalar<Scalar, 2> {
  using type = numext::uint16_t;
};
template <typename Scalar>
struct transpose_packet_scalar<Scalar, 4> {
  using type = float;
};
// Tiles of two-lane packets do not beat the staged tile of a compiler that vectorizes it.
template <typename Scalar>
struct transpose_packet_scalar<Scalar, 8> {
  using type = std::conditional_t<std::is_same<Scalar, double>::value, double, void>;
};
#else
template <>
struct transpose_packet_scalar<float> {
  using type = float;
};
template <>
struct transpose_packet_scalar<double> {
  using type = double;
};
template <>
struct transpose_packet_scalar<numext::int32_t> {
  using type = numext::int32_t;
};
#endif

template <typename Scalar>
struct has_packet_transpose {
  using PacketScalar = typename transpose_packet_scalar<Scalar>::type;
  static constexpr int kSize = packet_traits<PacketScalar>::size;
  static constexpr bool value = std::is_trivially_copyable<Scalar>::value &&
                                bool(packet_traits<PacketScalar>::Vectorizable) && (kSize >= 2) && (kSize <= 16);
};

// Other 1- and 2-byte elements use the 128-bit lane interleaves that SSE2, AVX2 and NEON share.
template <typename Scalar>
struct has_unpack_transpose {
#if defined(EIGEN_VECTORIZE_SSE2) || defined(EIGEN_VECTORIZE_NEON) || defined(EIGEN_VECTORIZE_SME)
  static constexpr bool value = std::is_trivially_copyable<Scalar>::value && sizeof(Scalar) <= 2;
#else
  static constexpr bool value = false;
#endif
};

template <typename Scalar>
using has_simd_transpose = bool_constant<(has_packet_transpose<Scalar>::value || has_unpack_transpose<Scalar>::value)>;

// 2D blocked transpose tile kernels. Narrow is the tile for shapes with a dimension below kTile, or the tile itself.
//   TileKind == 0: direct 8x8 tile (non-trivial or non-default-constructible scalars).
//   TileKind == 1: stack-staged 8x8 tile (avoids L1D thrashing for small trivially copyable scalars).
//   TileKind == 2: in-register SIMD PacketBlock transpose via internal::ptranspose.
//   TileKind == 3: network of 128-bit lane interleaves for 1- and 2-byte elements.
template <typename Scalar, typename Index,
          int TileKind = has_packet_transpose<Scalar>::value
                             ? 2
                             : (has_unpack_transpose<Scalar>::value
                                    ? 3
                                    : ((std::is_trivially_copyable<Scalar>::value &&
                                        std::is_default_constructible<Scalar>::value && (sizeof(Scalar) <= 16))
                                           ? 1
                                           : 0))>
struct Transpose2DBlockedScalar {
  using Narrow = Transpose2DBlockedScalar;
  static constexpr int kTile = 8;
  static constexpr bool kOuterCols = false;

  static void run_tile(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                       Index dst_row_stride) {
    for (int r = 0; r < kTile; ++r) {
      const Scalar* srow = src + r * src_row_stride;
      for (int c = 0; c < kTile; ++c) {
        dst[c * dst_row_stride + r] = srow[c];
      }
    }
  }
};

template <typename Scalar, typename Index>
struct Transpose2DBlockedScalar<Scalar, Index, 1> {
  using Narrow = Transpose2DBlockedScalar;
  static constexpr int kTile = 8;
  static constexpr bool kOuterCols = false;

  static void run_tile(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                       Index dst_row_stride) {
    Scalar tile[kTile][kTile];
    for (int r = 0; r < kTile; ++r) {
      const Scalar* srow = src + r * src_row_stride;
      for (int c = 0; c < kTile; ++c) {
        tile[c][r] = srow[c];
      }
    }
    for (int c = 0; c < kTile; ++c) {
      Scalar* drow = dst + c * dst_row_stride;
      for (int r = 0; r < kTile; ++r) {
        drow[r] = tile[c][r];
      }
    }
  }
};

// N x N tile of one N-element packet per row.
template <typename Scalar, typename Index, typename Packet>
struct TransposePacketTile {
  using Narrow = TransposePacketTile;
  using PacketScalar = typename unpacket_traits<Packet>::type;
  static constexpr int kTile = unpacket_traits<Packet>::size;
  static constexpr bool kOuterCols = true;

  static EIGEN_STRONG_INLINE void run_tile(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                           Scalar* EIGEN_RESTRICT dst, Index dst_row_stride) {
    PacketBlock<Packet, kTile> block;
    EIGEN_UNROLL_LOOP
    for (int r = 0; r < kTile; ++r) {
      block.packet[r] = ploadu<Packet>(reinterpret_cast<const PacketScalar*>(src + r * src_row_stride));
    }
    ptranspose(block);
    EIGEN_UNROLL_LOOP
    for (int c = 0; c < kTile; ++c) {
      pstoreu<PacketScalar>(reinterpret_cast<PacketScalar*>(dst + c * dst_row_stride), block.packet[c]);
    }
  }
};

template <typename Scalar, typename Index>
struct Transpose2DBlockedScalar<Scalar, Index, 2> {
  using PacketScalar = typename has_packet_transpose<Scalar>::PacketScalar;
  using Packet = typename packet_traits<PacketScalar>::type;
  using PacketTile = TransposePacketTile<Scalar, Index, Packet>;
  static constexpr int kPacketSize = packet_traits<PacketScalar>::size;
  // Widen narrow tiles of 8-byte or wider elements (e.g. Packet2d/Packet4d) to a cache line so each
  // 64-byte source cache line is consumed before sweeping across rows, staging
  // kPacketSize transposed destination rows (kTile packets) at a time so each
  // destination cache line is written contiguously.
  // Keep 32-bit-element tiles at their native packet width so 5..7-element strips stay
  // vectorized and tile alignment matches EIGEN_MAX_ALIGN_BYTES (e.g. 16 bytes on SSE2).
  static constexpr int kLine = 64 / static_cast<int>(sizeof(Scalar));
  static constexpr int kTile =
      (sizeof(Scalar) >= 8 && kPacketSize < kLine && (kLine % kPacketSize) == 0) ? kLine : kPacketSize;
  static constexpr int kStrips = kTile / kPacketSize;
  static constexpr bool kOuterCols = true;
#if defined(EIGEN_VECTORIZE_AVX512)
  using Narrow =
      std::conditional_t<kTile == 16, TransposePacketTile<Scalar, Index, typename unpacket_traits<Packet>::half>,
                         Transpose2DBlockedScalar>;
#else
  using Narrow = Transpose2DBlockedScalar;
#endif

  static EIGEN_STRONG_INLINE void run_tile(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                           Scalar* EIGEN_RESTRICT dst, Index dst_row_stride) {
    EIGEN_IF_CONSTEXPR (kStrips == 1) {
      PacketTile::run_tile(src, src_row_stride, dst, dst_row_stride);
    } else {
      for (int c = 0; c < kTile; c += kPacketSize) {
        Packet cols[kPacketSize][kStrips];
        for (int b = 0; b < kStrips; ++b) {
          PacketBlock<Packet, kPacketSize> block;
          for (int r = 0; r < kPacketSize; ++r) {
            block.packet[r] =
                ploadu<Packet>(reinterpret_cast<const PacketScalar*>(src + (b * kPacketSize + r) * src_row_stride + c));
          }
          ptranspose(block);
          for (int j = 0; j < kPacketSize; ++j) {
            cols[j][b] = block.packet[j];
          }
        }
        for (int j = 0; j < kPacketSize; ++j) {
          Scalar* drow = dst + (c + j) * dst_row_stride;
          for (int b = 0; b < kStrips; ++b) {
            pstoreu<PacketScalar>(reinterpret_cast<PacketScalar*>(drow + b * kPacketSize), cols[j][b]);
          }
        }
      }
    }
  }
};

#if defined(EIGEN_VECTORIZE_SSE2) || defined(EIGEN_VECTORIZE_NEON) || defined(EIGEN_VECTORIZE_SME)

// Interleaves the kBytes-wide elements in the low (high) half of each 128-bit lane of a and b.
template <size_t kBytes>
struct transpose_unpack;

#if defined(EIGEN_VECTORIZE_SSE2)
using TransposeVec128 = __m128i;

template <>
struct transpose_unpack<1> {
  static EIGEN_STRONG_INLINE __m128i lo(__m128i a, __m128i b) { return _mm_unpacklo_epi8(a, b); }
  static EIGEN_STRONG_INLINE __m128i hi(__m128i a, __m128i b) { return _mm_unpackhi_epi8(a, b); }
#if defined(EIGEN_VECTORIZE_AVX2)
  static EIGEN_STRONG_INLINE __m256i lo(__m256i a, __m256i b) { return _mm256_unpacklo_epi8(a, b); }
  static EIGEN_STRONG_INLINE __m256i hi(__m256i a, __m256i b) { return _mm256_unpackhi_epi8(a, b); }
#endif
};

template <>
struct transpose_unpack<2> {
  static EIGEN_STRONG_INLINE __m128i lo(__m128i a, __m128i b) { return _mm_unpacklo_epi16(a, b); }
  static EIGEN_STRONG_INLINE __m128i hi(__m128i a, __m128i b) { return _mm_unpackhi_epi16(a, b); }
#if defined(EIGEN_VECTORIZE_AVX2)
  static EIGEN_STRONG_INLINE __m256i lo(__m256i a, __m256i b) { return _mm256_unpacklo_epi16(a, b); }
  static EIGEN_STRONG_INLINE __m256i hi(__m256i a, __m256i b) { return _mm256_unpackhi_epi16(a, b); }
#endif
};

// Loads and stores of the unpack tiles. Lane 1 of a 256-bit register holds the row lane_stride after the one in lane 0.
struct TransposeUnpackIO {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE __m128i load_half(const Scalar* row) {
    return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row));
  }
  template <typename Scalar, typename Index>
  static EIGEN_STRONG_INLINE void load(const Scalar* row, Index /*lane_stride*/, __m128i& v) {
    v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row));
  }
  // Writes the low half of each lane to the row at dst and the high half to the next row.
  template <typename Scalar, typename Index>
  static EIGEN_STRONG_INLINE void store_columns(Scalar* dst, Index dst_row_stride, __m128i v) {
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), v);
    _mm_storeh_pi(reinterpret_cast<__m64*>(dst + dst_row_stride), _mm_castsi128_ps(v));
  }
#if defined(EIGEN_VECTORIZE_AVX2)
  template <typename Scalar, typename Index>
  static EIGEN_STRONG_INLINE void load(const Scalar* row, Index lane_stride, __m256i& v) {
    v = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row))),
                                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + lane_stride)), 1);
  }
  template <typename Scalar, typename Index>
  static EIGEN_STRONG_INLINE void store_columns(Scalar* dst, Index dst_row_stride, __m256i v) {
    v = _mm256_permute4x64_epi64(v, 0xD8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm256_castsi256_si128(v));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + dst_row_stride), _mm256_extracti128_si256(v, 1));
  }
#endif
};
#else
using TransposeVec128 = uint8x16_t;

template <>
struct transpose_unpack<1> {
  static EIGEN_STRONG_INLINE uint8x16_t lo(uint8x16_t a, uint8x16_t b) { return vzipq_u8(a, b).val[0]; }
  static EIGEN_STRONG_INLINE uint8x16_t hi(uint8x16_t a, uint8x16_t b) { return vzipq_u8(a, b).val[1]; }
};

template <>
struct transpose_unpack<2> {
  static EIGEN_STRONG_INLINE uint8x16_t lo(uint8x16_t a, uint8x16_t b) {
    return vreinterpretq_u8_u16(vzipq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)).val[0]);
  }
  static EIGEN_STRONG_INLINE uint8x16_t hi(uint8x16_t a, uint8x16_t b) {
    return vreinterpretq_u8_u16(vzipq_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)).val[1]);
  }
};

struct TransposeUnpackIO {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE uint8x16_t load_half(const Scalar* row) {
    return vcombine_u8(vld1_u8(reinterpret_cast<const uint8_t*>(row)), vdup_n_u8(0));
  }
  template <typename Scalar, typename Index>
  static EIGEN_STRONG_INLINE void load(const Scalar* row, Index /*lane_stride*/, uint8x16_t& v) {
    v = vld1q_u8(reinterpret_cast<const uint8_t*>(row));
  }
  template <typename Scalar, typename Index>
  static EIGEN_STRONG_INLINE void store_columns(Scalar* dst, Index dst_row_stride, uint8x16_t v) {
    vst1_u8(reinterpret_cast<uint8_t*>(dst), vget_low_u8(v));
    vst1_u8(reinterpret_cast<uint8_t*>(dst + dst_row_stride), vget_high_u8(v));
  }
};
#endif

// Interleaves the kBytes-wide elements of four rows a, b, c, d per 128-bit lane: on return the lanes of v[0], ..., v[3]
// hold consecutive 16-byte parts of a0 b0 c0 d0 a1 b1 c1 d1 ...
template <size_t kBytes, typename Vec>
EIGEN_STRONG_INLINE void transpose_unpack4(Vec (&v)[4]) {
  using Unpack = transpose_unpack<kBytes>;
  const Vec ac_lo = Unpack::lo(v[0], v[2]);
  const Vec ac_hi = Unpack::hi(v[0], v[2]);
  const Vec bd_lo = Unpack::lo(v[1], v[3]);
  const Vec bd_hi = Unpack::hi(v[1], v[3]);
  v[0] = Unpack::lo(ac_lo, bd_lo);
  v[1] = Unpack::hi(ac_lo, bd_lo);
  v[2] = Unpack::lo(ac_hi, bd_hi);
  v[3] = Unpack::hi(ac_hi, bd_hi);
}

// Finishes eight destination rows. On entry v[i] holds row i of 2-byte elements, or rows i and i + 4 of 1-byte elements
// interleaved; transpose_unpack4 leaves destination rows 2i and 2i + 1 in v[i].
template <typename Scalar, typename Index, typename Vec>
EIGEN_STRONG_INLINE void transpose_unpack_columns(Vec (&v)[4], Scalar* EIGEN_RESTRICT dst, Index dst_row_stride) {
  transpose_unpack4<sizeof(Scalar)>(v);
  TransposeUnpackIO::store_columns(dst, dst_row_stride, v[0]);
  TransposeUnpackIO::store_columns(dst + 2 * dst_row_stride, dst_row_stride, v[1]);
  TransposeUnpackIO::store_columns(dst + 4 * dst_row_stride, dst_row_stride, v[2]);
  TransposeUnpackIO::store_columns(dst + 6 * dst_row_stride, dst_row_stride, v[3]);
}

template <typename Scalar, typename Index>
struct TransposeByteTile8 {
  using Narrow = TransposeByteTile8;
  static constexpr int kTile = 8;
  static constexpr bool kOuterCols = true;

  static EIGEN_STRONG_INLINE void run_tile(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                           Scalar* EIGEN_RESTRICT dst, Index dst_row_stride) {
    TransposeVec128 v[4] = {load_rows(src, src_row_stride), load_rows(src + src_row_stride, src_row_stride),
                            load_rows(src + 2 * src_row_stride, src_row_stride),
                            load_rows(src + 3 * src_row_stride, src_row_stride)};
    transpose_unpack_columns(v, dst, dst_row_stride);
  }

 private:
  // Interleaves the row at src with the one four rows down.
  static EIGEN_STRONG_INLINE TransposeVec128 load_rows(const Scalar* src, Index src_row_stride) {
    return transpose_unpack<1>::lo(TransposeUnpackIO::load_half(src),
                                   TransposeUnpackIO::load_half(src + 4 * src_row_stride));
  }
};

template <typename Scalar, typename Index>
struct Transpose2DBlockedScalar<Scalar, Index, 3> {
  static constexpr int kTile = 16 / static_cast<int>(sizeof(Scalar));
  static constexpr bool kOuterCols = true;
  using Narrow = std::conditional_t<sizeof(Scalar) == 1, TransposeByteTile8<Scalar, Index>, Transpose2DBlockedScalar>;

  static EIGEN_STRONG_INLINE void run_tile(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                           Scalar* EIGEN_RESTRICT dst, Index dst_row_stride) {
#if defined(EIGEN_VECTORIZE_AVX2)
    run_lanes<__m256i>(src, src_row_stride, dst, dst_row_stride);
#else
    run_lanes<TransposeVec128>(src, src_row_stride, dst, dst_row_stride);
    run_lanes<TransposeVec128>(src + kHalf * src_row_stride, src_row_stride, dst + kHalf, dst_row_stride);
#endif
  }

 private:
  static constexpr int kHalf = kTile / 2;

  template <typename Vec>
  static EIGEN_STRONG_INLINE void run_lanes(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                            Scalar* EIGEN_RESTRICT dst, Index dst_row_stride) {
    using IO = TransposeUnpackIO;
    const Index lane_stride = kHalf * src_row_stride;
    Vec a[4];
    IO::load(src, lane_stride, a[0]);
    IO::load(src + src_row_stride, lane_stride, a[1]);
    IO::load(src + 2 * src_row_stride, lane_stride, a[2]);
    IO::load(src + 3 * src_row_stride, lane_stride, a[3]);
    EIGEN_IF_CONSTEXPR (sizeof(Scalar) == 2) {
      transpose_unpack_columns(a, dst, dst_row_stride);
    } else {
      using Unpack = transpose_unpack<1>;
      const Scalar* src4 = src + 4 * src_row_stride;
      Vec b[4];
      IO::load(src4, lane_stride, b[0]);
      IO::load(src4 + src_row_stride, lane_stride, b[1]);
      IO::load(src4 + 2 * src_row_stride, lane_stride, b[2]);
      IO::load(src4 + 3 * src_row_stride, lane_stride, b[3]);
      Vec lo[4] = {Unpack::lo(a[0], b[0]), Unpack::lo(a[1], b[1]), Unpack::lo(a[2], b[2]), Unpack::lo(a[3], b[3])};
      Vec hi[4] = {Unpack::hi(a[0], b[0]), Unpack::hi(a[1], b[1]), Unpack::hi(a[2], b[2]), Unpack::hi(a[3], b[3])};
      transpose_unpack_columns(lo, dst, dst_row_stride);
      transpose_unpack_columns(hi, dst + 8 * dst_row_stride, dst_row_stride);
    }
  }
};
#endif

template <int R, int C, typename Scalar, typename Index>
EIGEN_STRONG_INLINE void transpose_small_fixed_impl(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                                    Scalar* EIGEN_RESTRICT dst, Index dst_row_stride, std::true_type) {
  Transpose2DBlockedScalar<Scalar, Index, 2>::PacketTile::run_tile(src, src_row_stride, dst, dst_row_stride);
}

template <int R, int C, typename Scalar, typename Index>
EIGEN_STRONG_INLINE void transpose_small_fixed_impl(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                                    Scalar* EIGEN_RESTRICT dst, Index dst_row_stride, std::false_type) {
  EIGEN_UNROLL_LOOP
  for (int c = 0; c < C; ++c) {
    Scalar* drow = dst + c * dst_row_stride;
    EIGEN_UNROLL_LOOP
    for (int r = 0; r < R; ++r) {
      drow[r] = src[r * src_row_stride + c];
    }
  }
}

template <int R, int C, typename Scalar, typename Index>
EIGEN_STRONG_INLINE void transpose_small_fixed(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                               Scalar* EIGEN_RESTRICT dst, Index dst_row_stride) {
  transpose_small_fixed_impl<R, C>(
      src, src_row_stride, dst, dst_row_stride,
      bool_constant<(R == C && has_packet_transpose<Scalar>::value && has_packet_transpose<Scalar>::kSize == R)>());
}

template <typename Tile, typename Scalar, typename Index>
void transpose_2d_blocked_scalar(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                                 Index dst_row_stride, Index dst_cols, Index src_cols) {
  constexpr int kTile = Tile::kTile;
  Index r_full = (dst_cols / kTile) * kTile;
  Index c_full = (src_cols / kTile) * kTile;

  auto run_partial_rect = [&](Index r0, Index r1, Index c0, Index c1) {
    for (Index r = r0; r < r1; ++r) {
      const Scalar* srow = src + r * src_row_stride;
      for (Index c = c0; c < c1; ++c) {
        dst[c * dst_row_stride + r] = srow[c];
      }
    }
  };

  // Strip width for partial peels and tails (up to 32 elements, at least one
  // 64-byte cache line): bounds active source rows in SIMD column peels/tails
  // and active destination rows in the scalar/staged row tail.
  const Index kTailStrip = numext::mini<Index>(32, numext::maxi<Index>(kTile, static_cast<Index>(64 / sizeof(Scalar))));

  EIGEN_IF_CONSTEXPR (Tile::kOuterCols) {
    // Process short-row strips in kTile-wide row-outer chunks (contiguous source reads,
    // at most kTile active destination rows) and tall-column strips in r_strip-tall
    // column-outer chunks (contiguous destination writes, at most r_strip active source rows).
    auto run_partial_c = [&](Index r_lo, Index r_hi, Index c_lo, Index c_hi) {
      Index c0 = c_lo;
      for (; c_hi - c0 >= kTile; c0 += kTile) {
        run_partial_rect(r_lo, r_hi, c0, c0 + kTile);
      }
      if (c0 < c_hi) run_partial_rect(r_lo, r_hi, c0, c_hi);
    };
    // Widen the column-strip height when source rows are narrow (still well within
    // L1d without set-associativity conflicts) so sub-tile column peels and tails
    // (e.g. 5..7-element double strips) write longer contiguous destination runs.
    const size_t src_row_bytes = static_cast<size_t>(src_row_stride) * sizeof(Scalar);
    const size_t dst_row_bytes = static_cast<size_t>(dst_row_stride) * sizeof(Scalar);
    const Index r_strip = (src_row_bytes <= 64)
                              ? numext::maxi<Index>(kTailStrip, Index(128))
                              : ((src_row_bytes <= 512) ? numext::maxi<Index>(kTailStrip, Index(64)) : kTailStrip);
    auto run_partial_r = [&](Index r_lo, Index r_hi, Index c_lo, Index c_hi) {
      for (Index r0 = r_lo; r0 < r_hi;) {
        const Index r_end = (r_hi - r0 > r_strip) ? (r0 + r_strip) : r_hi;
        for (Index c = c_lo; c < c_hi; ++c) {
          Scalar* drow = dst + c * dst_row_stride;
          for (Index r = r0; r < r_end; ++r) {
            drow[r] = src[r * src_row_stride + c];
          }
        }
        r0 = r_end;
      }
    };

    // Peel a leading strip when an axis spans at least 512 bytes (8 cache lines)
    // and its row stride preserves kAlignBytes alignment (e.g. 16- or 32-byte-aligned
    // double allocations under SSE2/AVX2) so tiles do not straddle cache lines.
    constexpr int kAlignBytes = (kTile * sizeof(Scalar) < 64) ? int(kTile * sizeof(Scalar)) : 64;
    constexpr Index kAlignElems = Index(kAlignBytes / sizeof(Scalar));
    constexpr size_t kPeelMinBytes = 512;
    Index c_lead = 0;
    if (static_cast<size_t>(src_cols) * sizeof(Scalar) >= kPeelMinBytes && dst_cols >= kTile &&
        (src_row_bytes % kAlignBytes) == 0) {
      const Index lead = first_aligned<kAlignBytes>(src, kAlignElems);
      if (lead < kAlignElems) c_lead = lead;
    }
    Index r_lead = 0;
    if (static_cast<size_t>(dst_cols) * sizeof(Scalar) >= kPeelMinBytes && src_cols >= kTile &&
        (dst_row_bytes % kAlignBytes) == 0) {
      const Index lead = first_aligned<kAlignBytes>(dst, kAlignElems);
      if (lead < kAlignElems) r_lead = lead;
    }
    if (c_lead > 0 || r_lead > 0) {
      if (c_lead > 0) run_partial_r(Index(0), dst_cols, Index(0), c_lead);
      if (r_lead > 0) run_partial_c(Index(0), r_lead, c_lead, src_cols);
      src += r_lead * src_row_stride + c_lead;
      dst += c_lead * dst_row_stride + r_lead;
      dst_cols -= r_lead;
      src_cols -= c_lead;
      r_full = (dst_cols / kTile) * kTile;
      c_full = (src_cols / kTile) * kTile;
    }

    // Default to column-outer order to stream kTile contiguous destination rows
    // per column strip. When source rows are at least one 4 KiB page apart, switch
    // to row-outer order if the source stride dominates or c_full fits in one
    // 64-byte cache line so partial source lines are not evicted before reuse.
    // NEON tiles of 1- and 2-byte elements always use row-outer order, which favors
    // strided stores over strided loads. Whenever both axes exceed one strip, group
    // tiles into 64x64 macro-blocks if a strip touches rows a page apart or more
    // rows than fit in L1d: of the lines that are multiples of a power of two p
    // apart, a 32 KiB cache holds at most 32 KiB / p.
    if (r_full > 0 && c_full > 0) {
      constexpr Index kBlock = (kTile < 64) ? Index((64 / kTile) * kTile) : Index(kTile);
#if defined(EIGEN_VECTORIZE_NEON) || defined(EIGEN_VECTORIZE_SME)
      constexpr bool kStreamSource = sizeof(Scalar) <= 2;
#else
      constexpr bool kStreamSource = false;
#endif
      const bool r_outer =
          kStreamSource || ((src_row_bytes >= 4096) &&
                            (src_row_bytes > dst_row_bytes || static_cast<size_t>(c_full) * sizeof(Scalar) <= 64));
      const Index outer_len = r_outer ? r_full : c_full;
      const Index inner_len = r_outer ? c_full : r_full;
      const size_t strided_row_bytes = r_outer ? dst_row_bytes : src_row_bytes;
      const size_t strided_row_pow2 = strided_row_bytes & (~strided_row_bytes + 1);
      const bool evicts_l1 = static_cast<size_t>(inner_len) * strided_row_pow2 > 32768;
      const bool block_2d = (numext::maxi(src_row_bytes, strided_row_bytes) >= 4096 || evicts_l1) &&
                            (outer_len > kTile) && (inner_len > kBlock);
      const Index step_outer = block_2d ? kBlock : outer_len;
      const Index step_inner = block_2d ? kBlock : inner_len;
      auto run_tiled = [&](auto run_tile_at) {
        for (Index ob = 0; ob < outer_len;) {
          const Index o_end = (outer_len - ob > step_outer) ? (ob + step_outer) : outer_len;
          for (Index ib = 0; ib < inner_len;) {
            const Index i_end = (inner_len - ib > step_inner) ? (ib + step_inner) : inner_len;
            for (Index o0 = ob; o0 < o_end; o0 += kTile) {
              for (Index i0 = ib; i0 < i_end; i0 += kTile) {
                run_tile_at(o0, i0);
              }
            }
            ib = i_end;
          }
          ob = o_end;
        }
      };
      auto tile_at = [&](Index r0, Index c0) {
        Tile::run_tile(src + r0 * src_row_stride + c0, src_row_stride, dst + c0 * dst_row_stride + r0, dst_row_stride);
      };
      if (r_outer) {
        run_tiled(tile_at);
      } else {
        run_tiled([&](Index c0, Index r0) { tile_at(r0, c0); });
      }
      // The remaining rows and columns take tiles that overlap the whole ones: rewriting an element is harmless. With
      // the few lanes of wider elements, a tile costs more than the scalar loops below.
      EIGEN_IF_CONSTEXPR (sizeof(Scalar) <= 4) {
        const Index r_last = dst_cols - kTile;
        const Index c_last = src_cols - kTile;
        if (r_full < dst_cols) {
          for (Index c0 = 0; c0 < c_full; c0 += kTile) tile_at(r_last, c0);
        }
        if (c_full < src_cols) {
          for (Index r0 = 0; r0 < r_full; r0 += kTile) tile_at(r0, c_last);
          if (r_full < dst_cols) tile_at(r_last, c_last);
        }
        return;
      }
    }
    if (r_full < dst_cols) run_partial_c(r_full, dst_cols, Index(0), c_full);
    if (c_full < src_cols) run_partial_r(Index(0), dst_cols, c_full, src_cols);
  } else {
    // Scalar/staged 8x8 tiles keep r outer to read kTile contiguous source rows sequentially.
    for (Index r0 = 0; r0 < r_full; r0 += kTile) {
      for (Index c0 = 0; c0 < c_full; c0 += kTile) {
        Tile::run_tile(src + r0 * src_row_stride + c0, src_row_stride, dst + c0 * dst_row_stride + r0, dst_row_stride);
      }
      if (c_full < src_cols) {
        run_partial_rect(r0, r0 + kTile, c_full, src_cols);
      }
    }
    if (r_full < dst_cols) {
      for (Index c0 = 0; c0 < src_cols; c0 += kTailStrip) {
        run_partial_rect(r_full, dst_cols, c0, numext::mini(c0 + kTailStrip, src_cols));
      }
    }
  }
}

#if defined(EIGEN_VECTORIZE_SSE2)
// Kernels for K = 2, 3, 4 channels, one 128- or 256-bit register per channel. interleave() maps K planar rows to the
// packed sequence a0 b0 ... a1 b1 ..., and deinterleave() is its inverse. The packed side is a sequence of 16-byte
// chunks; a 256-bit register holds chunk i in its low lane and chunk i + K in its high lane, so that no element moves
// between lanes.

template <>
struct transpose_unpack<4> {
  static EIGEN_STRONG_INLINE __m128i lo(__m128i a, __m128i b) { return _mm_unpacklo_epi32(a, b); }
  static EIGEN_STRONG_INLINE __m128i hi(__m128i a, __m128i b) { return _mm_unpackhi_epi32(a, b); }
#if defined(EIGEN_VECTORIZE_AVX2)
  static EIGEN_STRONG_INLINE __m256i lo(__m256i a, __m256i b) { return _mm256_unpacklo_epi32(a, b); }
  static EIGEN_STRONG_INLINE __m256i hi(__m256i a, __m256i b) { return _mm256_unpackhi_epi32(a, b); }
#endif
};

template <>
struct transpose_unpack<8> {
  static EIGEN_STRONG_INLINE __m128i lo(__m128i a, __m128i b) { return _mm_unpacklo_epi64(a, b); }
  static EIGEN_STRONG_INLINE __m128i hi(__m128i a, __m128i b) { return _mm_unpackhi_epi64(a, b); }
#if defined(EIGEN_VECTORIZE_AVX2)
  static EIGEN_STRONG_INLINE __m256i lo(__m256i a, __m256i b) { return _mm256_unpacklo_epi64(a, b); }
  static EIGEN_STRONG_INLINE __m256i hi(__m256i a, __m256i b) { return _mm256_unpackhi_epi64(a, b); }
#endif
};

struct TransposeChannelIO {
  template <typename Scalar>
  static EIGEN_STRONG_INLINE void load(const Scalar* p, __m128i& v) {
    v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  }
  template <typename Scalar>
  static EIGEN_STRONG_INLINE void store(Scalar* p, __m128i v) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
  }
  // Stores the packed chunks r (128-bit) or 2r and 2r + 1 (256-bit) of the K registers in v.
  template <int r, typename Scalar, int K>
  static EIGEN_STRONG_INLINE void store_chunks(Scalar* packed, const __m128i (&v)[K]) {
    store(packed + r * (16 / sizeof(Scalar)), v[r % K]);
  }
#if defined(EIGEN_VECTORIZE_AVX2)
  template <typename Scalar>
  static EIGEN_STRONG_INLINE void load(const Scalar* p, __m256i& v) {
    v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
  }
  template <typename Scalar>
  static EIGEN_STRONG_INLINE void store(Scalar* p, __m256i v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
  }
  template <int r, typename Scalar, int K>
  static EIGEN_STRONG_INLINE void store_chunks(Scalar* packed, const __m256i (&v)[K]) {
    constexpr int kLanes = (2 * r) / K | (((2 * r + 1) / K + 2) << 4);
    store(packed + r * (32 / sizeof(Scalar)), _mm256_permute2x128_si256(v[(2 * r) % K], v[(2 * r + 1) % K], kLanes));
  }
#endif
  template <typename Scalar, typename Vec, int K>
  static EIGEN_STRONG_INLINE void store_packed(Scalar* packed, const Vec (&v)[K]) {
    store_chunks<0>(packed, v);
    store_chunks<1>(packed, v);
    EIGEN_IF_CONSTEXPR (K >= 3) store_chunks<2>(packed, v);
    EIGEN_IF_CONSTEXPR (K >= 4) store_chunks<3>(packed, v);
  }
  // Loads K registers of packed chunks.
  template <typename Scalar, typename Vec, int K>
  static EIGEN_STRONG_INLINE void load_packed(const Scalar* packed, Vec (&v)[K]) {
    constexpr int kChunk = 16 / static_cast<int>(sizeof(Scalar));
    TransposeUnpackIO::load(packed, K * kChunk, v[0]);
    TransposeUnpackIO::load(packed + kChunk, K * kChunk, v[1]);
    EIGEN_IF_CONSTEXPR (K >= 3) TransposeUnpackIO::load(packed + 2 * kChunk, K * kChunk, v[2 % K]);
    EIGEN_IF_CONSTEXPR (K >= 4) TransposeUnpackIO::load(packed + 3 * kChunk, K * kChunk, v[3 % K]);
  }
};

#if defined(EIGEN_VECTORIZE_SSSE3)
template <typename Mask, size_t... b>
EIGEN_STRONG_INLINE __m128i transpose_mask(std::index_sequence<b...>) {
  return _mm_setr_epi8(std::integral_constant<char, Mask::at(static_cast<int>(b))>::value...);
}
template <typename Mask>
EIGEN_STRONG_INLINE __m128i transpose_mask() {
  return transpose_mask<Mask>(std::make_index_sequence<16>());
}
// Shuffles the bytes of each 128-bit lane: byte b of the result is byte Mask::at(b) of v.
template <typename Mask>
EIGEN_STRONG_INLINE __m128i transpose_shuffle(__m128i v) {
  return _mm_shuffle_epi8(v, transpose_mask<Mask>());
}
#if defined(EIGEN_VECTORIZE_AVX2)
template <typename Mask>
EIGEN_STRONG_INLINE __m256i transpose_shuffle(__m256i v) {
  return _mm256_shuffle_epi8(v, _mm256_broadcastsi128_si256(transpose_mask<Mask>()));
}
#endif

// Collects the elements of each of the K = 2, 4 channels in a chunk.
template <int kBytes, int K>
struct transpose_gather {
  static constexpr int kCount = 16 / kBytes / K;
  static constexpr char at(int b) {
    const int i = b / kBytes;
    return static_cast<char>((i % kCount * K + i / kCount) * kBytes + b % kBytes);
  }
};
#endif

// The elements at the even (odd) positions of a, then those of b, per 128-bit lane.
template <int kBytes>
struct transpose_pack;

template <>
struct transpose_pack<1> {
  static EIGEN_STRONG_INLINE __m128i even(__m128i a, __m128i b) {
    const __m128i mask = _mm_set1_epi16(0x00FF);
    return _mm_packus_epi16(_mm_and_si128(a, mask), _mm_and_si128(b, mask));
  }
  static EIGEN_STRONG_INLINE __m128i odd(__m128i a, __m128i b) {
    return _mm_packus_epi16(_mm_srli_epi16(a, 8), _mm_srli_epi16(b, 8));
  }
#if defined(EIGEN_VECTORIZE_AVX2)
  static EIGEN_STRONG_INLINE __m256i even(__m256i a, __m256i b) {
    const __m256i mask = _mm256_set1_epi16(0x00FF);
    return _mm256_packus_epi16(_mm256_and_si256(a, mask), _mm256_and_si256(b, mask));
  }
  static EIGEN_STRONG_INLINE __m256i odd(__m256i a, __m256i b) {
    return _mm256_packus_epi16(_mm256_srli_epi16(a, 8), _mm256_srli_epi16(b, 8));
  }
#endif
};

#if defined(EIGEN_VECTORIZE_AVX2)
template <>
struct transpose_pack<2> {
  static EIGEN_STRONG_INLINE __m256i even(__m256i a, __m256i b) {
    const __m256i zero = _mm256_setzero_si256();
    return _mm256_packus_epi32(_mm256_blend_epi16(a, zero, 0xAA), _mm256_blend_epi16(b, zero, 0xAA));
  }
  static EIGEN_STRONG_INLINE __m256i odd(__m256i a, __m256i b) {
    return _mm256_packus_epi32(_mm256_srli_epi32(a, 16), _mm256_srli_epi32(b, 16));
  }
};

template <>
struct transpose_pack<4> {
  static EIGEN_STRONG_INLINE __m256i even(__m256i a, __m256i b) { return shuffle<0x88>(a, b); }
  static EIGEN_STRONG_INLINE __m256i odd(__m256i a, __m256i b) { return shuffle<0xDD>(a, b); }

 private:
  template <int kSelect>
  static EIGEN_STRONG_INLINE __m256i shuffle(__m256i a, __m256i b) {
    return _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), kSelect));
  }
};
#endif

// Size of the elements that the kernels may move as raw bytes, else 0.
template <typename Scalar>
using transpose_channel_bytes =
    std::integral_constant<int, std::is_trivially_copyable<Scalar>::value ? sizeof(Scalar) : 0>;

// Which kernels exist for K channels. Compilers vectorize the scalar loops well for 4- and 8-byte elements with 128-bit
// registers, for deinterleaving 8-byte elements, and for K = 3 with 8-byte elements. K = 3 needs SSE4.1, and
// deinterleaving 2-byte elements needs SSSE3.
template <int K, typename Scalar, typename Vec>
struct TransposeChannels {
  static constexpr bool kInterleave = false;
  static constexpr bool kDeinterleave = false;
};

template <typename Scalar, typename Vec>
struct TransposeChannels<2, Scalar, Vec> {
  static constexpr int kBytes = transpose_channel_bytes<Scalar>::value;
  static constexpr bool kWide = sizeof(Vec) == 32;
  static constexpr bool kInterleave = kBytes == 1 || kBytes == 2 || (kWide && (kBytes == 4 || kBytes == 8));
#if defined(EIGEN_VECTORIZE_SSSE3)
  static constexpr bool kDeinterleave = kBytes == 1 || kBytes == 2 || (kWide && kBytes == 4);
#else
  static constexpr bool kDeinterleave = kBytes == 1;
#endif

  static EIGEN_STRONG_INLINE void interleave(const Scalar* EIGEN_RESTRICT src, std::ptrdiff_t src_row_stride,
                                             Scalar* EIGEN_RESTRICT dst) {
    Vec a, b;
    TransposeChannelIO::load(src, a);
    TransposeChannelIO::load(src + src_row_stride, b);
    const Vec packed[2] = {transpose_unpack<kBytes>::lo(a, b), transpose_unpack<kBytes>::hi(a, b)};
    TransposeChannelIO::store_packed(dst, packed);
  }
  static EIGEN_STRONG_INLINE void deinterleave(const Scalar* EIGEN_RESTRICT src, __m128i (&rows)[2]) {
    __m128i v[2];
    TransposeChannelIO::load_packed(src, v);
#if defined(EIGEN_VECTORIZE_SSSE3)
    v[0] = transpose_shuffle<transpose_gather<kBytes, 2>>(v[0]);
    v[1] = transpose_shuffle<transpose_gather<kBytes, 2>>(v[1]);
    rows[0] = transpose_unpack<8>::lo(v[0], v[1]);
    rows[1] = transpose_unpack<8>::hi(v[0], v[1]);
#else
    rows[0] = transpose_pack<kBytes>::even(v[0], v[1]);
    rows[1] = transpose_pack<kBytes>::odd(v[0], v[1]);
#endif
  }
#if defined(EIGEN_VECTORIZE_AVX2)
  static EIGEN_STRONG_INLINE void deinterleave(const Scalar* EIGEN_RESTRICT src, __m256i (&rows)[2]) {
    // Whole registers are loaded here, so the packs leave the four quarters of a row in the order 0, 2, 1, 3.
    __m256i lo, hi;
    TransposeChannelIO::load(src, lo);
    TransposeChannelIO::load(src + 32 / kBytes, hi);
    rows[0] = _mm256_permute4x64_epi64(transpose_pack<kBytes>::even(lo, hi), 0xD8);
    rows[1] = _mm256_permute4x64_epi64(transpose_pack<kBytes>::odd(lo, hi), 0xD8);
  }
#endif
};

template <typename Scalar, typename Vec>
struct TransposeChannels<4, Scalar, Vec> {
  static constexpr int kBytes = transpose_channel_bytes<Scalar>::value;
  static constexpr bool kInterleave = TransposeChannels<2, Scalar, Vec>::kInterleave;
  static constexpr bool kDeinterleave = TransposeChannels<2, Scalar, Vec>::kDeinterleave;

  static EIGEN_STRONG_INLINE void interleave(const Scalar* EIGEN_RESTRICT src, std::ptrdiff_t src_row_stride,
                                             Scalar* EIGEN_RESTRICT dst) {
    Vec v[4];
    TransposeChannelIO::load(src, v[0]);
    TransposeChannelIO::load(src + src_row_stride, v[1]);
    TransposeChannelIO::load(src + 2 * src_row_stride, v[2]);
    TransposeChannelIO::load(src + 3 * src_row_stride, v[3]);
    transpose_unpack4<kBytes>(v);
    TransposeChannelIO::store_packed(dst, v);
  }
  static EIGEN_STRONG_INLINE void deinterleave(const Scalar* EIGEN_RESTRICT src, Vec (&rows)[4]) {
    Vec v[4];
    TransposeChannelIO::load_packed(src, v);
#if defined(EIGEN_VECTORIZE_SSSE3)
    // With the elements of each channel together, a chunk is a row of a 4 x 4 matrix of 4-byte words.
    EIGEN_IF_CONSTEXPR (kBytes < 4) {
      using Gather = transpose_gather<kBytes, 4>;
      v[0] = transpose_shuffle<Gather>(v[0]);
      v[1] = transpose_shuffle<Gather>(v[1]);
      v[2] = transpose_shuffle<Gather>(v[2]);
      v[3] = transpose_shuffle<Gather>(v[3]);
    }
    const Vec ab_lo = transpose_unpack<4>::lo(v[0], v[1]), ab_hi = transpose_unpack<4>::lo(v[2], v[3]);
    const Vec cd_lo = transpose_unpack<4>::hi(v[0], v[1]), cd_hi = transpose_unpack<4>::hi(v[2], v[3]);
    rows[0] = transpose_unpack<8>::lo(ab_lo, ab_hi);
    rows[1] = transpose_unpack<8>::hi(ab_lo, ab_hi);
    rows[2] = transpose_unpack<8>::lo(cd_lo, cd_hi);
    rows[3] = transpose_unpack<8>::hi(cd_lo, cd_hi);
#else
    const Vec ac_lo = transpose_pack<1>::even(v[0], v[1]), ac_hi = transpose_pack<1>::even(v[2], v[3]);
    const Vec bd_lo = transpose_pack<1>::odd(v[0], v[1]), bd_hi = transpose_pack<1>::odd(v[2], v[3]);
    rows[0] = transpose_pack<1>::even(ac_lo, ac_hi);
    rows[1] = transpose_pack<1>::even(bd_lo, bd_hi);
    rows[2] = transpose_pack<1>::odd(ac_lo, ac_hi);
    rows[3] = transpose_pack<1>::odd(bd_lo, bd_hi);
#endif
  }
};

#if defined(EIGEN_VECTORIZE_SSSE3) && defined(EIGEN_VECTORIZE_SSE4_1)
// Byte b of a mask for K = 3 and chunks of N = 16 / kBytes elements. Element p of chunk j belongs to channel
// (N * j + p) % 3. Since gcd(3, N) = 1, the N elements of a channel in chunks 0, 1, 2 have distinct positions p, namely
// (3 * i + k) % N for element i of channel k. So one blend and one shuffle per register suffice.
template <int kBytes, int j, int k>
struct transpose3_from_channel {
  static constexpr char at(int b) { return (16 / kBytes * j + b / kBytes) % 3 == k ? char(-1) : char(0); }
};
template <int kBytes, int k>
struct transpose3_gather {
  static constexpr char at(int b) {
    return static_cast<char>((3 * (b / kBytes) + k) % (16 / kBytes) * kBytes + b % kBytes);
  }
};
// Inverse of transpose3_gather: 3 * 11 = 1 modulo 4, 8 and 16.
template <int kBytes, int k>
struct transpose3_scatter {
  static constexpr char at(int b) {
    return static_cast<char>(11 * (b / kBytes + 16 / kBytes - k) % (16 / kBytes) * kBytes + b % kBytes);
  }
};

// The mask as the immediate operand of a blend of 2-byte elements.
template <typename Mask>
constexpr int transpose3_blend_bits() {
  int bits = 0;
  for (int i = 0; i < 8; ++i) bits |= (Mask::at(2 * i) & 1) << i;
  return bits;
}
template <int kBytes, typename Mask>
EIGEN_STRONG_INLINE __m128i transpose3_blend(__m128i a, __m128i b) {
  EIGEN_IF_CONSTEXPR (kBytes == 1) return _mm_blendv_epi8(a, b, transpose_mask<Mask>());
  constexpr int kBits = transpose3_blend_bits<Mask>();
  return _mm_blend_epi16(a, b, kBits);
}
// Bytes n, ..., 15 of lo, then bytes 0, ..., n - 1 of hi, per 128-bit lane.
template <int n>
EIGEN_STRONG_INLINE __m128i transpose_align(__m128i lo, __m128i hi) {
  return _mm_alignr_epi8(hi, lo, n);
}
#if defined(EIGEN_VECTORIZE_AVX2)
template <int kBytes, typename Mask>
EIGEN_STRONG_INLINE __m256i transpose3_blend(__m256i a, __m256i b) {
  EIGEN_IF_CONSTEXPR (kBytes == 1) {
    return _mm256_blendv_epi8(a, b, _mm256_broadcastsi128_si256(transpose_mask<Mask>()));
  }
  constexpr int kBits = transpose3_blend_bits<Mask>();
  return _mm256_blend_epi16(a, b, kBits);
}
template <int n>
EIGEN_STRONG_INLINE __m256i transpose_align(__m256i lo, __m256i hi) {
  return _mm256_alignr_epi8(hi, lo, n);
}
#endif

template <typename Scalar, typename Vec>
struct TransposeChannels<3, Scalar, Vec> {
  static constexpr int kBytes = transpose_channel_bytes<Scalar>::value;
  static constexpr bool kInterleave = kBytes == 1 || kBytes == 2 || (kBytes == 4 && sizeof(Vec) == 32);
  static constexpr bool kDeinterleave = kInterleave;

  static EIGEN_STRONG_INLINE void interleave(const Scalar* EIGEN_RESTRICT src, std::ptrdiff_t src_row_stride,
                                             Scalar* EIGEN_RESTRICT dst) {
    Vec a, b, c;
    TransposeChannelIO::load(src, a);
    TransposeChannelIO::load(src + src_row_stride, b);
    TransposeChannelIO::load(src + 2 * src_row_stride, c);
    a = transpose_shuffle<transpose3_scatter<kBytes, 0>>(a);
    b = transpose_shuffle<transpose3_scatter<kBytes, 1>>(b);
    c = transpose_shuffle<transpose3_scatter<kBytes, 2>>(c);
    const Vec packed[3] = {chunk<0>(a, b, c), chunk<1>(a, b, c), chunk<2>(a, b, c)};
    TransposeChannelIO::store_packed(dst, packed);
  }
  static EIGEN_STRONG_INLINE void deinterleave(const Scalar* EIGEN_RESTRICT src, Vec (&rows)[3]) {
    Vec v[3];
    TransposeChannelIO::load_packed(src, v);
    EIGEN_IF_CONSTEXPR (kBytes == 1) {
      // Bytes have no blend with an immediate mask; whole runs of a channel move instead.
      using Gather = transpose3_gather<kBytes, 0>;
      const Vec acb = transpose_shuffle<Gather>(v[0]);  // a0-5 c0-4 b0-4
      const Vec bac = transpose_shuffle<Gather>(v[1]);  // b5-10 a6-10 c5-9
      const Vec cba = transpose_shuffle<Gather>(v[2]);  // c10-15 b11-15 a11-15
      const Vec ba = transpose_align<11>(acb, bac);     // b0-10 a6-10
      const Vec cb = transpose_align<11>(bac, cba);     // c5-15 b11-15
      const Vec ac = transpose_align<11>(cba, acb);     // a11-15 a0-5 c0-4
      const Vec a = transpose_align<11>(ba, ac);        // a6-15 a0-5
      const Vec b = transpose_align<11>(cb, ba);        // b11-15 b0-10
      rows[0] = transpose_align<10>(a, a);
      rows[1] = transpose_align<5>(b, b);
      rows[2] = transpose_align<11>(ac, cb);
    } else {
      rows[0] = channel<0>(v[0], v[1], v[2]);
      rows[1] = channel<1>(v[0], v[1], v[2]);
      rows[2] = channel<2>(v[0], v[1], v[2]);
    }
  }

 private:
  template <int j>
  static EIGEN_STRONG_INLINE Vec chunk(Vec a, Vec b, Vec c) {
    const Vec ab = transpose3_blend<kBytes, transpose3_from_channel<kBytes, j, 1>>(a, b);
    return transpose3_blend<kBytes, transpose3_from_channel<kBytes, j, 2>>(ab, c);
  }
  template <int k>
  static EIGEN_STRONG_INLINE Vec channel(Vec v0, Vec v1, Vec v2) {
    const Vec v01 = transpose3_blend<kBytes, transpose3_from_channel<kBytes, 1, k>>(v0, v1);
    const Vec v = transpose3_blend<kBytes, transpose3_from_channel<kBytes, 2, k>>(v01, v2);
    return transpose_shuffle<transpose3_gather<kBytes, k>>(v);
  }
};
#endif  // EIGEN_VECTORIZE_SSSE3 && EIGEN_VECTORIZE_SSE4_1

// (De)interleaves rows of n elements with registers of type Vec; false if there is no such kernel or n is less than one
// register. The last step may overlap the one before it.
template <int K, typename Vec, typename Scalar,
          std::enable_if_t<!TransposeChannels<K, Scalar, Vec>::kInterleave, int> = 0>
EIGEN_STRONG_INLINE bool transpose_interleave_simd(const Scalar*, std::ptrdiff_t, Scalar*, std::ptrdiff_t) {
  return false;
}
template <int K, typename Vec, typename Scalar,
          std::enable_if_t<TransposeChannels<K, Scalar, Vec>::kInterleave, int> = 0>
EIGEN_STRONG_INLINE bool transpose_interleave_simd(const Scalar* EIGEN_RESTRICT src, std::ptrdiff_t src_row_stride,
                                                   Scalar* EIGEN_RESTRICT dst, std::ptrdiff_t n) {
  constexpr std::ptrdiff_t kStep = sizeof(Vec) / sizeof(Scalar);
  if (n < kStep) return false;
  for (std::ptrdiff_t i = 0; i < n - kStep; i += kStep) {
    TransposeChannels<K, Scalar, Vec>::interleave(src + i, src_row_stride, dst + K * i);
  }
  TransposeChannels<K, Scalar, Vec>::interleave(src + (n - kStep), src_row_stride, dst + K * (n - kStep));
  return true;
}

// Deinterleaves kCount registers per row and stores those of one row together.
template <int K, typename Vec, int kCount, typename Scalar>
EIGEN_STRONG_INLINE void transpose_deinterleave_step(const Scalar* EIGEN_RESTRICT src, Scalar* EIGEN_RESTRICT dst,
                                                     std::ptrdiff_t dst_row_stride) {
  constexpr std::ptrdiff_t kStep = sizeof(Vec) / sizeof(Scalar);
  Vec rows[kCount][K];
  for (int j = 0; j < kCount; ++j) TransposeChannels<K, Scalar, Vec>::deinterleave(src + K * j * kStep, rows[j]);
  for (int k = 0; k < K; ++k) {
    for (int j = 0; j < kCount; ++j) TransposeChannelIO::store(dst + k * dst_row_stride + j * kStep, rows[j][k]);
  }
}

template <int K, typename Vec, typename Scalar,
          std::enable_if_t<!TransposeChannels<K, Scalar, Vec>::kDeinterleave, int> = 0>
EIGEN_STRONG_INLINE bool transpose_deinterleave_simd(const Scalar*, Scalar*, std::ptrdiff_t, std::ptrdiff_t) {
  return false;
}
template <int K, typename Vec, typename Scalar,
          std::enable_if_t<TransposeChannels<K, Scalar, Vec>::kDeinterleave, int> = 0>
EIGEN_STRONG_INLINE bool transpose_deinterleave_simd(const Scalar* EIGEN_RESTRICT src, Scalar* EIGEN_RESTRICT dst,
                                                     std::ptrdiff_t dst_row_stride, std::ptrdiff_t n) {
  // A step writes one aligned cache line per row, or what eight registers hold: a line whose parts are stored between
  // those of other rows costs more once the rows miss the L1 cache.
  constexpr int kCount = numext::mini(64 / static_cast<int>(sizeof(Vec)), 8 / K);
  constexpr std::ptrdiff_t kStep = sizeof(Vec) / sizeof(Scalar);
  constexpr std::ptrdiff_t kBigStep = kCount * kStep;
  constexpr int kAlignBytes = kCount * static_cast<int>(sizeof(Vec));
  constexpr std::ptrdiff_t kPeelMinCols = 512 / sizeof(Scalar);
  if (n < kStep) return false;
  std::ptrdiff_t i = 0;
  if (n >= kPeelMinCols) {
    i = first_aligned<kAlignBytes>(dst, kBigStep);
    if (i > 0) transpose_deinterleave_step<K, Vec, kCount>(src, dst, dst_row_stride);
  }
  for (; i <= n - kBigStep; i += kBigStep) {
    transpose_deinterleave_step<K, Vec, kCount>(src + K * i, dst + i, dst_row_stride);
  }
  for (; i <= n - kStep; i += kStep) transpose_deinterleave_step<K, Vec, 1>(src + K * i, dst + i, dst_row_stride);
  if (i < n) transpose_deinterleave_step<K, Vec, 1>(src + K * (n - kStep), dst + (n - kStep), dst_row_stride);
  return true;
}
#endif  // EIGEN_VECTORIZE_SSE2

template <int K, typename Scalar, typename Index>
EIGEN_DONT_INLINE void transpose_interleave(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                            Scalar* EIGEN_RESTRICT dst, Index dst_row_stride, Index src_cols) {
#if defined(EIGEN_VECTORIZE_AVX2)
  if (dst_row_stride == K && transpose_interleave_simd<K, __m256i>(src, src_row_stride, dst, src_cols)) return;
#endif
#if defined(EIGEN_VECTORIZE_SSE2)
  if (dst_row_stride == K && transpose_interleave_simd<K, __m128i>(src, src_row_stride, dst, src_cols)) return;
#endif
  transpose_interleave_scalar<K>(src, src_row_stride, dst, dst_row_stride, src_cols);
}

template <int K, typename Scalar, typename Index>
EIGEN_DONT_INLINE void transpose_deinterleave(const Scalar* EIGEN_RESTRICT src, Index src_row_stride,
                                              Scalar* EIGEN_RESTRICT dst, Index dst_row_stride, Index dst_cols) {
#if defined(EIGEN_VECTORIZE_AVX2)
  if (src_row_stride == K && transpose_deinterleave_simd<K, __m256i>(src, dst, dst_row_stride, dst_cols)) return;
#endif
#if defined(EIGEN_VECTORIZE_SSE2)
  if (src_row_stride == K && transpose_deinterleave_simd<K, __m128i>(src, dst, dst_row_stride, dst_cols)) return;
#endif
  transpose_deinterleave_scalar<K>(src, src_row_stride, dst, dst_row_stride, dst_cols);
}

template <typename Scalar, typename Index>
struct Transpose2DKernel {
  static void run(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                  Index dst_row_stride, Index dst_cols, Index src_cols) {
    if (src_cols >= 8) {
      if (dst_cols == 2) {
        transpose_interleave<2>(src, src_row_stride, dst, dst_row_stride, src_cols);
        return;
      }
      if (dst_cols == 3) {
        transpose_interleave<3>(src, src_row_stride, dst, dst_row_stride, src_cols);
        return;
      }
      if (dst_cols == 4) {
        transpose_interleave<4>(src, src_row_stride, dst, dst_row_stride, src_cols);
        return;
      }
    }
    if (dst_cols >= 8) {
      if (src_cols == 2) {
        transpose_deinterleave<2>(src, src_row_stride, dst, dst_row_stride, dst_cols);
        return;
      }
      if (src_cols == 3) {
        transpose_deinterleave<3>(src, src_row_stride, dst, dst_row_stride, dst_cols);
        return;
      }
      if (src_cols == 4) {
        transpose_deinterleave<4>(src, src_row_stride, dst, dst_row_stride, dst_cols);
        return;
      }
    }
    // ptrdiff_t strides keep the tiles independent of the tensor's index type.
    using Tile = Transpose2DBlockedScalar<Scalar, std::ptrdiff_t>;
    const std::ptrdiff_t src_rs = src_row_stride, dst_rs = dst_row_stride, rows = dst_cols, cols = src_cols;
    if (numext::mini(rows, cols) >= Tile::kTile) {
      transpose_2d_blocked_scalar<Tile>(src, src_rs, dst, dst_rs, rows, cols);
    } else {
      transpose_2d_blocked_scalar<typename Tile::Narrow>(src, src_rs, dst, dst_rs, rows, cols);
    }
  }
};

// 2D blocked copy where each logical element is `word_elems` contiguous scalars.
template <typename Scalar, typename Index>
struct Transpose2DWordsKernel {
  static void run(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                  Index dst_row_stride, Index dst_cols, Index src_cols, Index word_elems) {
    if (word_elems <= 16 && (run_fused<2>(src, src_row_stride, dst, dst_row_stride, dst_cols, src_cols, word_elems) ||
                             run_fused<4>(src, src_row_stride, dst, dst_row_stride, dst_cols, src_cols, word_elems) ||
                             run_fused<8>(src, src_row_stride, dst, dst_row_stride, dst_cols, src_cols, word_elems) ||
                             run_fused<16>(src, src_row_stride, dst, dst_row_stride, dst_cols, src_cols, word_elems))) {
      return;
    }
    constexpr Index kTile = 8;
    if (static_cast<size_t>(word_elems) * sizeof(Scalar) < 64 && dst_row_stride > src_row_stride) {
      // Write consecutive sub-cache-line words sequentially along destination rows.
      for (Index c0 = 0; c0 < src_cols; c0 += kTile) {
        const Index c1 = numext::mini(c0 + kTile, src_cols);
        for (Index r0 = 0; r0 < dst_cols; r0 += kTile) {
          const Index r1 = numext::mini(r0 + kTile, dst_cols);
          for (Index c = c0; c < c1; ++c) {
            Scalar* drow = dst + c * dst_row_stride;
            for (Index r = r0; r < r1; ++r) {
              transpose_copy_contiguous(drow + r * word_elems, src + r * src_row_stride + c * word_elems, word_elems);
            }
          }
        }
      }
      return;
    }
    for (Index r0 = 0; r0 < dst_cols; r0 += kTile) {
      const Index r1 = numext::mini(r0 + kTile, dst_cols);
      for (Index c0 = 0; c0 < src_cols; c0 += kTile) {
        const Index c1 = numext::mini(c0 + kTile, src_cols);
        for (Index r = r0; r < r1; ++r) {
          const Scalar* srow = src + r * src_row_stride;
          for (Index c = c0; c < c1; ++c) {
            transpose_copy_contiguous(dst + c * dst_row_stride + r * word_elems, srow + c * word_elems, word_elems);
          }
        }
      }
    }
  }

 private:
  template <int K>
  using fuses = bool_constant<(std::is_trivially_copyable<Scalar>::value && K * sizeof(Scalar) <= 16)>;

  // Transposes words of K scalars as single elements. Both row strides are multiples of the word size.
  template <int K, std::enable_if_t<fuses<K>::value, int> = 0>
  static bool run_fused(const Scalar* EIGEN_RESTRICT src, Index src_row_stride, Scalar* EIGEN_RESTRICT dst,
                        Index dst_row_stride, Index dst_cols, Index src_cols, Index word_elems) {
    if (word_elems != K) return false;
    using Word = TransposeWord<K * sizeof(Scalar)>;
    Transpose2DKernel<Word, Index>::run(reinterpret_cast<const Word*>(src), src_row_stride / K,
                                        reinterpret_cast<Word*>(dst), dst_row_stride / K, dst_cols, src_cols);
    return true;
  }
  template <int K, std::enable_if_t<!fuses<K>::value, int> = 0>
  static bool run_fused(const Scalar*, Index, Scalar*, Index, Index, Index, Index) {
    return false;
  }
};

// Tile width for elements of elem_bytes bytes, each one Scalar or one word; 1 if strips need no alignment to tiles.
template <typename Scalar>
int transpose_tile_size(size_t elem_bytes) {
  using Index = std::ptrdiff_t;
  if (elem_bytes == sizeof(Scalar)) return Transpose2DBlockedScalar<Scalar, Index>::kTile;
  EIGEN_IF_CONSTEXPR (!std::is_trivially_copyable<Scalar>::value) return 1;
  if (elem_bytes == 2) return Transpose2DBlockedScalar<TransposeWord<2>, Index>::kTile;
  if (elem_bytes == 4) return Transpose2DBlockedScalar<TransposeWord<4>, Index>::kTile;
  if (elem_bytes == 8) return Transpose2DBlockedScalar<TransposeWord<8>, Index>::kTile;
  if (elem_bytes == 16) return Transpose2DBlockedScalar<TransposeWord<16>, Index>::kTile;
  return 1;
}

template <typename OuterAxis, size_t kMaxDims, typename Index>
EIGEN_STRONG_INLINE void decode_outer_offsets(const array<OuterAxis, kMaxDims>& axes, int num_axes, Index idx,
                                              array<Index, kMaxDims>& coords, Index& src_off, Index& dst_off) {
  src_off = 0;
  dst_off = 0;
  for (int i = num_axes - 1; i >= 0; --i) {
    const Index coord = idx % axes[i].dim;
    idx /= axes[i].dim;
    coords[i] = coord;
    src_off += coord * axes[i].in_stride;
    dst_off += coord * axes[i].out_stride;
  }
}

template <typename OuterAxis, size_t kMaxDims, typename Index>
EIGEN_STRONG_INLINE void step_outer_offsets(const array<OuterAxis, kMaxDims>& axes, int num_axes,
                                            array<Index, kMaxDims>& coords, Index& src_off, Index& dst_off) {
  for (int i = num_axes - 1; i >= 0; --i) {
    if (++coords[i] < axes[i].dim) {
      src_off += axes[i].in_stride;
      dst_off += axes[i].out_stride;
      return;
    }
    coords[i] = 0;
    src_off -= axes[i].in_span;
    dst_off -= axes[i].out_span;
  }
}

// Invokes fn(src_off, dst_off) across [idx_begin, idx_end) without per-step division.
template <typename OuterAxis, size_t kMaxDims, typename Index, typename Fn>
EIGEN_STRONG_INLINE void for_each_outer_offset(const array<OuterAxis, kMaxDims>& axes, int num_axes, Index idx_begin,
                                               Index idx_end, Fn&& fn) {
  const Index count = idx_end - idx_begin;
  if (count <= 0) return;
  if (num_axes == 0) {
    fn(Index(0), Index(0));
    return;
  }
  if (num_axes == 1) {
    const Index in_s = axes[0].in_stride;
    const Index out_s = axes[0].out_stride;
    for (Index i = idx_begin; i < idx_end; ++i) {
      fn(i * in_s, i * out_s);
    }
    return;
  }
  array<Index, kMaxDims> coords;
  Index src_off = 0;
  Index dst_off = 0;
  decode_outer_offsets(axes, num_axes, idx_begin, coords, src_off, dst_off);
  for (Index i = 0;;) {
    fn(src_off, dst_off);
    if (++i == count) break;
    step_outer_offsets(axes, num_axes, coords, src_off, dst_off);
  }
}

template <typename Scalar, int NumDims, typename Index, typename KernelFn>
EIGEN_STRONG_INLINE void dispatch_over_slabs(const TensorTransposePlan<NumDims, Index>& plan, const Scalar* s_base,
                                             Scalar* d_base, Index a_begin, Index a_end, Index b_begin, Index b_end,
                                             KernelFn&& kernel) {
  for_each_outer_offset(plan.above_b, plan.num_above_b, a_begin, a_end, [&](Index src_a, Index dst_a) {
    const Scalar* sa = s_base + src_a;
    Scalar* da = d_base + dst_a;
    for_each_outer_offset(plan.below_b, plan.num_below_b, b_begin, b_end,
                          [&](Index src_b, Index dst_b) { kernel(sa + src_b, da + dst_b); });
  });
}

template <int K, typename Scalar, int NumDims, typename Index>
EIGEN_STRONG_INLINE void dispatch_small_square(const TensorTransposePlan<NumDims, Index>& plan, const Scalar* s_base,
                                               Scalar* d_base, Index a_begin, Index a_end, Index b_begin, Index b_end) {
  const Index src_rs = plan.src_row_stride;
  const Index dst_rs = plan.dst_row_stride;
  if (src_rs == K && dst_rs == K) {
    dispatch_over_slabs(plan, s_base, d_base, a_begin, a_end, b_begin, b_end,
                        [&](const Scalar* s, Scalar* d) { transpose_small_fixed<K, K>(s, Index(K), d, Index(K)); });
  } else {
    dispatch_over_slabs(plan, s_base, d_base, a_begin, a_end, b_begin, b_end,
                        [&](const Scalar* s, Scalar* d) { transpose_small_fixed<K, K>(s, src_rs, d, dst_rs); });
  }
}

// Page-strided source rows that pack several innermost middle-axis slices into
// one 64-byte line are transposed in strips over both the row and the middle
// axis. Returns the strip length along the middle axis (256 source bytes), or 0
// when the plan has no such layout.
template <typename Scalar, int NumDims, typename Index>
Index transpose_middle_axis_strip(const TensorTransposePlan<NumDims, Index>& plan) {
  if (plan.word_elems != 1 || plan.num_below_b == 0) return 0;
  if (static_cast<size_t>(plan.src_row_stride) * sizeof(Scalar) < 4096) return 0;
  const size_t b_stride_bytes =
      static_cast<size_t>(plan.below_b[static_cast<size_t>(plan.num_below_b - 1)].in_stride) * sizeof(Scalar);
  if (b_stride_bytes >= 64) return 0;
  return static_cast<Index>(numext::div_ceil<size_t>(256, b_stride_bytes));
}

template <typename Scalar, int NumDims, typename Index>
void execute_transpose_2d_range(const TensorTransposePlan<NumDims, Index>& plan, const Scalar* src, Scalar* dst,
                                Index a_begin, Index a_end, Index b_begin, Index b_end, Index r_begin, Index r_end,
                                Index c_begin, Index c_end) {
  const Index r_count = r_end - r_begin;
  const Index c_count = c_end - c_begin;
  const Index src_rs = plan.src_row_stride;
  const Index dst_rs = plan.dst_row_stride;
  const Scalar* s_base = src + r_begin * src_rs + c_begin * plan.word_elems;
  Scalar* d_base = dst + c_begin * dst_rs + r_begin * plan.word_elems;

  if (plan.word_elems != 1) {
    const Index word_elems = plan.word_elems;
    dispatch_over_slabs(plan, s_base, d_base, a_begin, a_end, b_begin, b_end, [&](const Scalar* s, Scalar* d) {
      Transpose2DWordsKernel<Scalar, Index>::run(s, src_rs, d, dst_rs, r_count, c_count, word_elems);
    });
    return;
  }

  // Hoist kernel selection out of the outer/middle slab loops to avoid per-slice
  // dispatch overhead on batches of small matrices and deep reversals.
  if (r_count == c_count && r_count <= 4) {
    if (r_count == 2) {
      dispatch_small_square<2>(plan, s_base, d_base, a_begin, a_end, b_begin, b_end);
      return;
    }
    if (r_count == 3) {
      dispatch_small_square<3>(plan, s_base, d_base, a_begin, a_end, b_begin, b_end);
      return;
    }
    if (r_count == 4) {
      dispatch_small_square<4>(plan, s_base, d_base, a_begin, a_end, b_begin, b_end);
      return;
    }
  }
  using Tile = Transpose2DBlockedScalar<Scalar, std::ptrdiff_t>;
  constexpr Index kTile = Tile::kTile;
  constexpr Index kMinTile = Tile::Narrow::kTile;
  if (r_count < kMinTile && c_count < kMinTile) {
    dispatch_over_slabs(plan, s_base, d_base, a_begin, a_end, b_begin, b_end, [&](const Scalar* s, Scalar* d) {
      for (Index r = 0; r < r_count; ++r) {
        const Scalar* srow = s + r * src_rs;
        for (Index c = 0; c < c_count; ++c) {
          d[c * dst_rs + r] = srow[c];
        }
      }
    });
    return;
  }

  // Tile the row and middle axes into 256-byte strips (peeling dst to 64-byte
  // alignment when strides preserve it) to reuse source lines without 4 KiB TLB
  // scatter or split cache-line writes on 16- or 32-byte-aligned tensors.
  constexpr size_t kStripBytes = 256;
  constexpr Index kLineElems = static_cast<Index>(Aligned64 / sizeof(Scalar));
  constexpr Index kLineDiv = (kLineElems > 0) ? kLineElems : Index(1);
  const Index r_strip = numext::maxi<Index>(kTile, (static_cast<Index>(kStripBytes / sizeof(Scalar)) / kTile) * kTile);
  const Index b_strip = transpose_middle_axis_strip<Scalar>(plan);
  if (b_strip > 0 && (b_end - b_begin) > 1 && r_count > r_strip) {
    bool can_peel = (kLineElems > 1) && (Aligned64 % sizeof(Scalar)) == 0 && (r_strip % kLineDiv) == 0 &&
                    (static_cast<size_t>(dst_rs) * sizeof(Scalar)) % Aligned64 == 0;
    for (int i = 0; can_peel && i < plan.num_below_b; ++i) {
      can_peel =
          (static_cast<size_t>(plan.below_b[static_cast<size_t>(i)].out_stride) * sizeof(Scalar)) % Aligned64 == 0;
    }
    for_each_outer_offset(plan.above_b, plan.num_above_b, a_begin, a_end, [&](Index src_a, Index dst_a) {
      const Scalar* sa = s_base + src_a;
      Scalar* da = d_base + dst_a;
      Index lead = 0;
      if (can_peel) {
        const Index aligned = first_aligned<Aligned64>(da, kLineElems);
        if (aligned > 0 && aligned < kLineElems) lead = aligned;
      }
      for (Index b0 = b_begin; b0 < b_end;) {
        const Index b1 = (b_end - b0 > b_strip) ? (b0 + b_strip) : b_end;
        for (Index r0 = 0; r0 < r_count;) {
          const Index step = (r0 == 0 && lead > 0) ? lead : r_strip;
          const Index r_len = (r_count - r0 > step) ? step : (r_count - r0);
          const Scalar* sr = sa + r0 * src_rs;
          Scalar* dr = da + r0;
          for_each_outer_offset(plan.below_b, plan.num_below_b, b0, b1, [&](Index src_b, Index dst_b) {
            Transpose2DKernel<Scalar, Index>::run(sr + src_b, src_rs, dr + dst_b, dst_rs, r_len, c_count);
          });
          r0 += r_len;
        }
        b0 = b1;
      }
    });
    return;
  }

  dispatch_over_slabs(plan, s_base, d_base, a_begin, a_end, b_begin, b_end, [&](const Scalar* s, Scalar* d) {
    Transpose2DKernel<Scalar, Index>::run(s, src_rs, d, dst_rs, r_count, c_count);
  });
}

template <typename Scalar, int NumDims, typename Index>
void execute_transpose_plan_single_thread(const TensorTransposePlan<NumDims, Index>& plan, const Scalar* src,
                                          Scalar* dst) {
  using Kind = typename TensorTransposePlan<NumDims, Index>::Kind;
  switch (plan.kind) {
    case Kind::kEmpty:
      return;
    case Kind::kScalar:
      *dst = *src;
      return;
    case Kind::kContiguous1D:
      transpose_copy_contiguous(dst, src, plan.total_size);
      return;
    case Kind::kTranspose2D:
      execute_transpose_2d_range(plan, src, dst, Index(0), plan.total_above_b, Index(0), plan.total_below_b, Index(0),
                                 plan.dst_cols, Index(0), plan.src_cols);
      return;
  }
}

template <typename Scalar, int NumDims, typename Index, typename Device>
struct TensorTransposeExecutor {
  template <typename InDimensions>
  static void run(const Device&, const InDimensions& in_dims, const array<int, NumDims>& shuffle, int layout,
                  const Scalar* src, Scalar* dst) {
    TensorTransposePlan<NumDims, Index> plan;
    plan.build(in_dims, shuffle, layout);
    execute_transpose_plan_single_thread(plan, src, dst);
  }
};

#endif  // !EIGEN_GPU_COMPILE_PHASE && !__SYCL_DEVICE_ONLY__

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_TENSOR_TENSOR_TRANSPOSE_H

// Separate guard so a second inclusion of contrib/Eigen/Tensor with
// EIGEN_USE_THREADS defined activates the ThreadPoolDevice specialization.
#if defined(EIGEN_USE_THREADS) && !defined(EIGEN_TENSOR_TENSOR_TRANSPOSE_THREADS_H)
#define EIGEN_TENSOR_TENSOR_TRANSPOSE_THREADS_H

namespace Eigen {
namespace internal {

template <>
struct is_cpu_shuffle_device<ThreadPoolDevice> : std::true_type {};

#if !defined(EIGEN_GPU_COMPILE_PHASE) && !defined(__SYCL_DEVICE_ONLY__)

template <int NumDims, typename Index>
struct TransposeTaskPartition {
  enum class Mode { kSerial, kAboveB, kCStrips, kRStrips, kBelowB, kWords };

  Mode mode = Mode::kSerial;
  Index strip_size = 0;
  Index num_strips = 1;
  Index total_units = 1;

  static size_t alignedStep(size_t unit_bytes, size_t align) {
    const size_t min_for_cacheline = numext::div_ceil<size_t>(64, numext::maxi<size_t>(1, unit_bytes));
    return numext::div_ceil<size_t>(min_for_cacheline, align) * align;
  }

  void recordIfBetter(Mode m, Index s_size, Index n_strips, Index units) {
    if (units > total_units) {
      mode = m;
      strip_size = s_size;
      num_strips = n_strips;
      total_units = units;
    }
  }

  bool tryStrips(Mode m, Index dim, size_t unit_bytes, size_t align, Index total_above_b, size_t want_units) {
    const size_t step = alignedStep(unit_bytes, align);
    const size_t dim_u = static_cast<size_t>(dim);
    const size_t nstrips_u = numext::div_ceil<size_t>(dim_u, step);
    if (nstrips_u < 2) return false;
    // Since nstrips_u >= 2, step < dim <= total_size and total_above_b * nstrips_u <= total_size.
    const Index s_size = static_cast<Index>(step);
    const Index n_strips = static_cast<Index>(nstrips_u);
    const Index units = total_above_b * n_strips;
    recordIfBetter(m, s_size, n_strips, units);
    return static_cast<size_t>(units) >= want_units;
  }

  // Units are page-sized strips of words in destination order: fine enough for
  // parallelFor to cut equal blocks at any thread count, and contiguous in dst.
  bool tryWords(const TensorTransposePlan<NumDims, Index>& plan, size_t scalar_bytes, size_t elem_bytes,
                size_t want_units) {
    if (plan.word_elems <= 1 || elem_bytes < 64) return false;
    constexpr size_t kStripBytes = 4096;
    const Index total_words = plan.total_above_b * plan.src_cols * plan.total_below_b * plan.dst_cols;
    const size_t line_elems = alignedStep(scalar_bytes, 1);
    const size_t word_u = static_cast<size_t>(plan.word_elems);
    const size_t s_u = numext::mini<size_t>(
        word_u, numext::div_ceil<size_t>(numext::div_ceil<size_t>(kStripBytes, scalar_bytes), line_elems) * line_elems);
    const size_t n_strips_u = numext::div_ceil<size_t>(word_u, s_u);
    // n_strips_u <= word_elems, so units <= total_size.
    const Index units = total_words * static_cast<Index>(n_strips_u);
    if (units < 2) return false;
    recordIfBetter(Mode::kWords, static_cast<Index>(s_u), static_cast<Index>(n_strips_u), units);
    return static_cast<size_t>(units) >= want_units;
  }

  template <typename Scalar>
  void init(const TensorTransposePlan<NumDims, Index>& plan, int max_threads) {
    if (max_threads <= 1) return;
    const size_t want_threads = static_cast<size_t>(max_threads);
    const size_t scalar_bytes = sizeof(Scalar);
    const size_t elem_bytes = static_cast<size_t>(plan.word_elems) * scalar_bytes;
    const size_t dst_row_bytes = static_cast<size_t>(plan.dst_row_stride) * scalar_bytes;
    const size_t below_row_bytes = static_cast<size_t>(plan.dst_cols) * elem_bytes;
    // Align strips to the tile width; words that are not fused into one element are already contiguous runs.
    const size_t tile_align = static_cast<size_t>(transpose_tile_size<Scalar>(elem_bytes));

    // Large contiguous words (e.g. swapping small batch/time axes) are plain copies.
    if (elem_bytes >= 4096 && tryWords(plan, scalar_bytes, elem_bytes, want_threads * 4)) return;

    if (plan.total_above_b >= 2) {
      recordIfBetter(Mode::kAboveB, Index(1), Index(1), plan.total_above_b);
      // Require enough slabs for parallelFor to balance across threads while
      // keeping large batches of small matrices in single-call slab ranges.
      if (static_cast<size_t>(plan.total_above_b) >= want_threads * 32) return;
    }

    // With middle-axis strips, split across whole strips of that axis: each task
    // writes whole, contiguous output rows and keeps the full row range, which
    // the strip kernel needs.
    const Index b_strip = transpose_middle_axis_strip<Scalar>(plan);
    if (b_strip > 0 && tryStrips(Mode::kBelowB, plan.total_below_b, below_row_bytes, static_cast<size_t>(b_strip),
                                 plan.total_above_b, want_threads)) {
      return;
    }

    if (tryStrips(Mode::kCStrips, plan.src_cols, dst_row_bytes, tile_align, plan.total_above_b, want_threads * 2)) {
      return;
    }

    // Row strips write disjoint output elements even when middle axes are present.
    if (tryStrips(Mode::kRStrips, plan.dst_cols, elem_bytes, tile_align, plan.total_above_b, want_threads)) return;

    if (plan.total_below_b >= 2) {
      if (tryStrips(Mode::kBelowB, plan.total_below_b, below_row_bytes, 1, plan.total_above_b, want_threads)) return;
    }

    tryWords(plan, scalar_bytes, elem_bytes, want_threads * 4);
  }

  template <typename Scalar>
  void run_range(const TensorTransposePlan<NumDims, Index>& plan, const Scalar* src, Scalar* dst, Eigen::Index first,
                 Eigen::Index last) const {
    if (mode == Mode::kAboveB) {
      execute_transpose_2d_range(plan, src, dst, static_cast<Index>(first), static_cast<Index>(last), Index(0),
                                 plan.total_below_b, Index(0), plan.dst_cols, Index(0), plan.src_cols);
      return;
    }

    if (mode == Mode::kWords) {
      array<Index, TensorTransposePlan<NumDims, Index>::kMaxDims> coords;
      Eigen::Index u = first;
      while (u < last) {
        const Index ws_begin = static_cast<Index>(u % num_strips);
        const Eigen::Index rem_in_word = static_cast<Eigen::Index>(num_strips - ws_begin);
        const Eigen::Index take = numext::mini<Eigen::Index>(last - u, rem_in_word);
        const Index w_lo = ws_begin * strip_size;
        const Index w_span = (take == rem_in_word) ? (plan.word_elems - w_lo) : static_cast<Index>(take) * strip_size;

        Index word_idx = static_cast<Index>(u / num_strips);
        const Index r = word_idx % plan.dst_cols;
        word_idx /= plan.dst_cols;
        const Index b = word_idx % plan.total_below_b;
        word_idx /= plan.total_below_b;
        const Index c = word_idx % plan.src_cols;
        const Index a = word_idx / plan.src_cols;

        Index src_a = 0, dst_a = 0, src_b = 0, dst_b = 0;
        if (plan.num_above_b > 0) decode_outer_offsets(plan.above_b, plan.num_above_b, a, coords, src_a, dst_a);
        if (plan.num_below_b > 0) decode_outer_offsets(plan.below_b, plan.num_below_b, b, coords, src_b, dst_b);
        const Index src_off = src_a + src_b + r * plan.src_row_stride + c * plan.word_elems + w_lo;
        const Index dst_off = dst_a + dst_b + c * plan.dst_row_stride + r * plan.word_elems + w_lo;
        transpose_copy_contiguous(dst + dst_off, src + src_off, w_span);
        u += take;
      }
      return;
    }

    const Index limit =
        (mode == Mode::kCStrips) ? plan.src_cols : ((mode == Mode::kRStrips) ? plan.dst_cols : plan.total_below_b);
    Eigen::Index u = first;
    while (u < last) {
      const Index a = static_cast<Index>(u / num_strips);
      const Index s_begin = static_cast<Index>(u % num_strips);
      const Eigen::Index rem_in_a = static_cast<Eigen::Index>(num_strips - s_begin);
      const Eigen::Index take = numext::mini<Eigen::Index>(last - u, rem_in_a);
      const Index lo = s_begin * strip_size;
      const Index hi = lo + ((take == rem_in_a) ? (limit - lo) : static_cast<Index>(take) * strip_size);
      if (mode == Mode::kCStrips) {
        execute_transpose_2d_range(plan, src, dst, a, a + 1, Index(0), plan.total_below_b, Index(0), plan.dst_cols, lo,
                                   hi);
      } else if (mode == Mode::kRStrips) {
        execute_transpose_2d_range(plan, src, dst, a, a + 1, Index(0), plan.total_below_b, lo, hi, Index(0),
                                   plan.src_cols);
      } else {
        execute_transpose_2d_range(plan, src, dst, a, a + 1, lo, hi, Index(0), plan.dst_cols, Index(0), plan.src_cols);
      }
      u += take;
    }
  }
};

template <typename Scalar, int NumDims, typename Index>
struct TensorTransposeExecutor<Scalar, NumDims, Index, ThreadPoolDevice> {
  using Plan = TensorTransposePlan<NumDims, Index>;
  using Partition = TransposeTaskPartition<NumDims, Index>;

  static TensorOpCost coeffCost(bool is_contiguous_or_word) {
    const double eb = static_cast<double>(sizeof(Scalar));
    const bool memory_bound =
        std::is_trivially_copyable<Scalar>::value && (is_contiguous_or_word || has_simd_transpose<Scalar>::value);
    return TensorOpCost(eb, eb, memory_bound ? 0.0 : 1.0);
  }

  static bool buildParallelPlan(const ThreadPoolDevice& device, const Plan& plan, Partition& part,
                                TensorOpCost& unit_cost) {
    const int max_threads = device.numThreads();
    if (max_threads <= 1) return false;
    const TensorOpCost cost = coeffCost(plan.word_elems > 1);
    if (TensorCostModel<ThreadPoolDevice>::numThreads(static_cast<double>(plan.total_size), cost, max_threads) <= 1) {
      return false;
    }
    part.template init<Scalar>(plan, max_threads);
    if (part.total_units <= 1) return false;
    unit_cost = cost * (static_cast<double>(plan.total_size) / static_cast<double>(part.total_units));
    return true;
  }

  static std::function<Eigen::Index(Eigen::Index)> contiguousAligner(Eigen::Index total) {
    return [total](Eigen::Index size) {
      constexpr Eigen::Index kAlign = static_cast<Eigen::Index>((64 + sizeof(Scalar) - 1) / sizeof(Scalar));
      return (total - size >= kAlign) ? (numext::div_ceil<Eigen::Index>(size, kAlign) * kAlign) : total;
    };
  }

  template <typename InDimensions>
  static void run(const ThreadPoolDevice& device, const InDimensions& in_dims, const array<int, NumDims>& shuffle,
                  int layout, const Scalar* src, Scalar* dst) {
    Plan plan;
    plan.build(in_dims, shuffle, layout);
    if (plan.kind == Plan::Kind::kContiguous1D) {
      EIGEN_IF_CONSTEXPR (std::is_trivially_copyable<Scalar>::value) {
        device.memcpy(static_cast<void*>(dst), static_cast<const void*>(src),
                      static_cast<size_t>(plan.total_size) * sizeof(Scalar));
        return;
      }
      const Eigen::Index total = static_cast<Eigen::Index>(plan.total_size);
      device.parallelFor(total, coeffCost(true), contiguousAligner(total),
                         [src, dst](Eigen::Index first, Eigen::Index last) {
                           transpose_copy_contiguous(dst + first, src + first, static_cast<Index>(last - first));
                         });
      return;
    }
    Partition part;
    TensorOpCost unit_cost;
    if (plan.kind != Plan::Kind::kTranspose2D || !buildParallelPlan(device, plan, part, unit_cost)) {
      execute_transpose_plan_single_thread(plan, src, dst);
      return;
    }
    device.parallelFor(static_cast<Eigen::Index>(part.total_units), unit_cost,
                       [&plan, &part, src, dst](Eigen::Index first, Eigen::Index last) {
                         part.run_range(plan, src, dst, first, last);
                       });
  }

  template <typename InDimensions, typename DoneCallback>
  static void runAsync(const ThreadPoolDevice& device, const InDimensions& in_dims, const array<int, NumDims>& shuffle,
                       int layout, const Scalar* src, Scalar* dst, DoneCallback done) {
    Plan plan;
    plan.build(in_dims, shuffle, layout);
    if (plan.kind == Plan::Kind::kContiguous1D) {
      const Eigen::Index total = static_cast<Eigen::Index>(plan.total_size);
      device.parallelForAsync(
          total, coeffCost(true), contiguousAligner(total),
          [src, dst](Eigen::Index first, Eigen::Index last) {
            transpose_copy_contiguous(dst + first, src + first, static_cast<Index>(last - first));
          },
          std::move(done));
      return;
    }
    Partition part;
    TensorOpCost unit_cost;
    if (plan.kind != Plan::Kind::kTranspose2D || !buildParallelPlan(device, plan, part, unit_cost)) {
      execute_transpose_plan_single_thread(plan, src, dst);
      done();
      return;
    }
    const Eigen::Index total_units = static_cast<Eigen::Index>(part.total_units);
    device.parallelForAsync(
        total_units, unit_cost,
        [plan, part, src, dst](Eigen::Index first, Eigen::Index last) { part.run_range(plan, src, dst, first, last); },
        std::move(done));
  }
};

#endif  // !EIGEN_GPU_COMPILE_PHASE && !__SYCL_DEVICE_ONLY__

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_TENSOR_TENSOR_TRANSPOSE_THREADS_H
