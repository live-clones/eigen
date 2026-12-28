// Benchmarks for Eigen Tensor shuffling (transpose / permutation).
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_USE_THREADS

#include <benchmark/benchmark.h>
#include <contrib/Eigen/Tensor>
#include <Eigen/ThreadPool>

using namespace Eigen;

using Scalar = float;

// --- Rank-2 transpose ---
template <typename T>
static void BM_Shuffle2D_Typed(benchmark::State& state) {
  const int M = static_cast<int>(state.range(0));
  const int N = static_cast<int>(state.range(1));

  Tensor<T, 2> A(M, N);
  Tensor<T, 2> B(N, M);
  A.setRandom();

  Eigen::array<int, 2> perm = {1, 0};

  for (auto _ : state) {
    B = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }

  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < M; ++i) {
      if (B(j, i) != A(i, j)) {
        state.SkipWithError("validation failed");
        return;
      }
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * M * N * sizeof(T) * 2);
}

static void BM_Shuffle2D(benchmark::State& state) { BM_Shuffle2D_Typed<Scalar>(state); }

// --- Identity shuffle (no permutation, measures overhead) ---
static void BM_ShuffleIdentity(benchmark::State& state) {
  const int M = state.range(0);
  const int N = state.range(1);

  Tensor<Scalar, 2> A(M, N);
  Tensor<Scalar, 2> B(M, N);
  A.setRandom();

  Eigen::array<int, 2> perm = {0, 1};

  for (auto _ : state) {
    B = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }
  state.SetBytesProcessed(state.iterations() * M * N * sizeof(Scalar) * 2);
}

// --- Rank-3 permutation ---
static void BM_Shuffle3D(benchmark::State& state) {
  const int D0 = state.range(0);
  const int D1 = state.range(1);
  const int D2 = state.range(2);

  Tensor<Scalar, 3> A(D0, D1, D2);
  A.setRandom();

  // Permutation (2, 0, 1)
  Eigen::array<int, 3> perm = {2, 0, 1};

  for (auto _ : state) {
    Tensor<Scalar, 3> B = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }
  state.SetBytesProcessed(state.iterations() * D0 * D1 * D2 * sizeof(Scalar) * 2);
}

// --- Rank-4 permutation (NCHW -> NHWC layout conversion) ---
static void BM_Shuffle4D_NCHW_to_NHWC(benchmark::State& state) {
  const int N = state.range(0);
  const int C = state.range(1);
  const int H = state.range(2);

  Tensor<Scalar, 4> A(N, C, H, H);
  A.setRandom();

  // NCHW -> NHWC: permute (0, 2, 3, 1)
  Eigen::array<int, 4> perm = {0, 2, 3, 1};

  for (auto _ : state) {
    Tensor<Scalar, 4> B = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }
  state.SetBytesProcessed(state.iterations() * N * C * H * H * sizeof(Scalar) * 2);
}

// --- Row-major rank-4 {0, 2, 1, 3}: swaps two middle axes over words of C scalars ---
template <typename T>
static void BM_Shuffle4D_SwapHW_Typed(benchmark::State& state) {
  const int N = static_cast<int>(state.range(0));
  const int H = static_cast<int>(state.range(1));
  const int W = static_cast<int>(state.range(2));
  const int C = static_cast<int>(state.range(3));

  Tensor<T, 4, RowMajor> A(N, H, W, C);
  Tensor<T, 4, RowMajor> B(N, W, H, C);
  A.setRandom();

  const Eigen::array<int, 4> perm = {0, 2, 1, 3};

  for (auto _ : state) {
    B = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }

  for (int n = 0; n < N; ++n) {
    for (int h = 0; h < H; ++h) {
      for (int w = 0; w < W; ++w) {
        for (int c = 0; c < C; ++c) {
          if (B(n, w, h, c) != A(n, h, w, c)) {
            state.SkipWithError("validation failed");
            return;
          }
        }
      }
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * N * H * W * C * sizeof(T) * 2);
}

// --- Expression-sourced shuffles (packet path) ---
// An expression argument has no raw buffer, so the shuffle cannot use its
// block path and serves packets instead. Permutations that preserve the
// inner dimension load whole packets from one inner run; inner-shuffled
// permutations gather, but still compute the index mapping once per packet.
static void BM_ShuffleExprInnerPreserved(benchmark::State& state) {
  const int D0 = state.range(0);
  const int D1 = state.range(1);
  const int D2 = state.range(2);

  Tensor<Scalar, 3> A(D0, D1, D2);
  A.setRandom();

  // Permutation (0, 2, 1): the inner (first, ColMajor) dimension stays.
  Eigen::array<int, 3> perm = {0, 2, 1};

  Tensor<Scalar, 3> B;
  for (auto _ : state) {
    B = (A + A.constant(Scalar(1))).shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }

  // Validate outside the timed loop.
  for (int i = 0; i < D0; ++i) {
    for (int j = 0; j < D2; ++j) {
      for (int k = 0; k < D1; ++k) {
        if (B(i, j, k) != A(i, k, j) + Scalar(1)) {
          state.SkipWithError("validation failed");
          return;
        }
      }
    }
  }
  state.SetBytesProcessed(state.iterations() * D0 * D1 * D2 * sizeof(Scalar) * 2);
}

static void BM_ShuffleExprInnerShuffled(benchmark::State& state) {
  const int D0 = state.range(0);
  const int D1 = state.range(1);
  const int D2 = state.range(2);

  Tensor<Scalar, 3> A(D0, D1, D2);
  A.setRandom();

  // Permutation (2, 0, 1): the inner dimension changes.
  Eigen::array<int, 3> perm = {2, 0, 1};

  Tensor<Scalar, 3> B;
  for (auto _ : state) {
    B = (A + A.constant(Scalar(1))).shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }

  for (int i = 0; i < D2; ++i) {
    for (int j = 0; j < D0; ++j) {
      for (int k = 0; k < D1; ++k) {
        if (B(i, j, k) != A(j, k, i) + Scalar(1)) {
          state.SkipWithError("validation failed");
          return;
        }
      }
    }
  }
  state.SetBytesProcessed(state.iterations() * D0 * D1 * D2 * sizeof(Scalar) * 2);
}

// Lvalue: packet writes through a shuffled destination.
static void BM_ShuffleWrite(benchmark::State& state) {
  const int D0 = state.range(0);
  const int D1 = state.range(1);
  const int D2 = state.range(2);

  // Destination shuffled with inner-preserving permutation (0, 2, 1).
  Eigen::array<int, 3> perm = {0, 2, 1};

  Tensor<Scalar, 3> src(D0, D2, D1);
  src.setRandom();
  Tensor<Scalar, 3> dst(D0, D1, D2);
  dst.setZero();
  Eigen::array<Index, 3> no_strides = {1, 1, 1};

  for (auto _ : state) {
    // Unit striding disables block evaluation while preserving packet access,
    // forcing the shuffled lvalue's writePacket path.
    dst.shuffle(perm) = src.stride(no_strides);
    benchmark::DoNotOptimize(dst.data());
    benchmark::ClobberMemory();
  }

  for (int i = 0; i < D0; ++i) {
    for (int j = 0; j < D2; ++j) {
      for (int k = 0; k < D1; ++k) {
        if (dst(i, k, j) != src(i, j, k)) {
          state.SkipWithError("validation failed");
          return;
        }
      }
    }
  }
  state.SetBytesProcessed(state.iterations() * D0 * D1 * D2 * sizeof(Scalar) * 2);
}

// --- Batched transposes of rows x cols matrices ---
template <typename T>
static void shuffle_matrix_batch(benchmark::State& state, int batch, int rows, int cols) {
  Tensor<T, 3, RowMajor> A(batch, rows, cols);
  Tensor<T, 3, RowMajor> B(batch, cols, rows);
  A.setRandom();

  Eigen::array<int, 3> perm = {0, 2, 1};

  for (auto _ : state) {
    B = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }

  for (int i = 0; i < batch; ++i) {
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        if (B(i, c, r) != A(i, r, c)) {
          state.SkipWithError("validation failed");
          return;
        }
      }
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * batch * rows * cols * sizeof(T) * 2);
}

template <typename T>
static void BM_ShuffleSmallMatrixBatch_Typed(benchmark::State& state) {
  const int K = static_cast<int>(state.range(1));
  shuffle_matrix_batch<T>(state, static_cast<int>(state.range(0)), K, K);
}

static void BM_ShuffleSmallMatrixBatch(benchmark::State& state) { BM_ShuffleSmallMatrixBatch_Typed<Scalar>(state); }

// Interleaves 2, 3 or 4 rows, or deinterleaves as many columns.
template <typename T>
static void BM_ShuffleChannels(benchmark::State& state) {
  shuffle_matrix_batch<T>(state, static_cast<int>(state.range(0)), static_cast<int>(state.range(1)),
                          static_cast<int>(state.range(2)));
}

// --- ThreadPool variants ---

template <typename T>
static void BM_Shuffle2D_ThreadPool_Typed(benchmark::State& state) {
  const int M = static_cast<int>(state.range(0));
  const int N = static_cast<int>(state.range(1));
  const int threads = static_cast<int>(state.range(2));

  Tensor<T, 2> A(M, N);
  Tensor<T, 2> B(N, M);
  A.setRandom();

  ThreadPool tp(threads);
  ThreadPoolDevice dev(&tp, threads);

  Eigen::array<int, 2> perm = {1, 0};

  for (auto _ : state) {
    B.device(dev) = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }

  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < M; ++i) {
      if (B(j, i) != A(i, j)) {
        state.SkipWithError("validation failed");
        return;
      }
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * M * N * sizeof(T) * 2);
  state.counters["threads"] = threads;
}

static void BM_Shuffle2D_ThreadPool(benchmark::State& state) { BM_Shuffle2D_ThreadPool_Typed<Scalar>(state); }

static void BM_Shuffle4D_NCHW_to_NHWC_ThreadPool(benchmark::State& state) {
  const int N = state.range(0);
  const int C = state.range(1);
  const int H = state.range(2);
  const int threads = state.range(3);

  Tensor<Scalar, 4> A(N, C, H, H);
  Tensor<Scalar, 4> B(N, H, H, C);
  A.setRandom();

  ThreadPool tp(threads);
  ThreadPoolDevice dev(&tp, threads);

  // NCHW -> NHWC: permute (0, 2, 3, 1)
  Eigen::array<int, 4> perm = {0, 2, 3, 1};

  for (auto _ : state) {
    B.device(dev) = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }
  state.SetBytesProcessed(state.iterations() * N * C * H * H * sizeof(Scalar) * 2);
  state.counters["threads"] = threads;
}

// Row-major rank-3 permutations with a short inner axis under a middle axis
// ({2, 1, 0}) or two small swapped outer axes over a large contiguous word ({1, 0, 2}).
static void BM_Shuffle3D_RowMajor_ThreadPool(benchmark::State& state) {
  const int D0 = static_cast<int>(state.range(0));
  const int D1 = static_cast<int>(state.range(1));
  const int D2 = static_cast<int>(state.range(2));
  const int reverse_all = static_cast<int>(state.range(3));
  const int threads = static_cast<int>(state.range(4));

  const Eigen::array<int, 3> perm = reverse_all ? Eigen::array<int, 3>{2, 1, 0} : Eigen::array<int, 3>{1, 0, 2};
  const Eigen::array<int, 3> in_dims = {D0, D1, D2};

  Tensor<Scalar, 3, RowMajor> A(D0, D1, D2);
  Tensor<Scalar, 3, RowMajor> B(in_dims[perm[0]], in_dims[perm[1]], in_dims[perm[2]]);
  A.setRandom();

  ThreadPool tp(threads);
  ThreadPoolDevice dev(&tp, threads);

  for (auto _ : state) {
    B.device(dev) = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }

  for (int i = 0; i < D0; i += numext::maxi(1, D0 / 16)) {
    for (int j = 0; j < D1; j += numext::maxi(1, D1 / 16)) {
      for (int k = 0; k < D2; k += numext::maxi(1, D2 / 16)) {
        const Scalar expected = A(i, j, k);
        const Scalar actual = reverse_all ? B(k, j, i) : B(j, i, k);
        if (actual != expected) {
          state.SkipWithError("validation failed");
          return;
        }
      }
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * D0 * D1 * D2 * sizeof(Scalar) * 2);
  state.counters["threads"] = threads;
}

// Row-major batched rank-2 transposes ({0, 2, 1}) exercising outer-slab
// partitioning when the batch size is not a multiple of the thread count.
static void BM_ShuffleBatch2D_ThreadPool(benchmark::State& state) {
  const int batch = static_cast<int>(state.range(0));
  const int M = static_cast<int>(state.range(1));
  const int N = static_cast<int>(state.range(2));
  const int threads = static_cast<int>(state.range(3));

  Tensor<Scalar, 3, RowMajor> A(batch, M, N);
  Tensor<Scalar, 3, RowMajor> B(batch, N, M);
  A.setRandom();

  ThreadPool tp(threads);
  ThreadPoolDevice dev(&tp, threads);

  const Eigen::array<int, 3> perm = {0, 2, 1};

  for (auto _ : state) {
    B.device(dev) = A.shuffle(perm);
    benchmark::DoNotOptimize(B.data());
    benchmark::ClobberMemory();
  }

  for (int b = 0; b < batch; ++b) {
    for (int i = 0; i < M; ++i) {
      for (int j = 0; j < N; ++j) {
        if (B(b, j, i) != A(b, i, j)) {
          state.SkipWithError("validation failed");
          return;
        }
      }
    }
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * batch * M * N * sizeof(Scalar) * 2);
  state.counters["threads"] = threads;
}

// clang-format off
#define SHUFFLE_2D_SIZES \
  ->Args({256, 256})->Args({512, 512})->Args({1024, 1024})->Args({2048, 2048}) \
  ->Args({1000, 1000})->Args({1001, 1000})->Args({1000, 1001}) \
  ->Args({64, 4096})->Args({4096, 64})

// Power-of-two and odd sizes, and strips of 12 rows or columns that hold no full 16-wide tile.
#define SHUFFLE_2D_WIDTH_SIZES \
  ->Args({64, 64})->Args({100, 100})->Args({256, 256})->Args({1000, 1000})->Args({1001, 1003}) \
  ->Args({1024, 1024})->Args({2048, 2048})->Args({256, 4096})->Args({4096, 256})->Args({12, 4096})->Args({4096, 12})

// {batch, K}: K x K matrices of one 8- or 16-wide tile, or with K mod 8 in {1, 2, 5, 7}, so that no tile divides K.
#define SHUFFLE_SMALL_SIZES ->ArgsProduct({{16}, {5, 8, 9, 10, 13, 15, 16, 17, 18, 21, 33}})

// {batch, rows, cols}: long channels in and out of cache, and batches of short ones.
#define SHUFFLE_CHANNEL_SIZES \
  ->ArgsProduct({{1}, {2, 3, 4}, {16384, 1000003}})->ArgsProduct({{1024}, {2, 3, 4}, {24, 60}}) \
  ->ArgsProduct({{1}, {16384, 1000003}, {2, 3, 4}})->ArgsProduct({{1024}, {24, 60}, {2, 3, 4}})

// {batch, height, width, channels}
#define SHUFFLE_4D_WORD_SIZES ->ArgsProduct({{2}, {256}, {257}, {2, 4}})

#define SHUFFLE_3D_SIZES \
  ->Args({64, 64, 64})->Args({128, 128, 64})->Args({32, 256, 256})

// {batch, channels, h}: pure Cartesian product.
#define SHUFFLE_4D_SIZES ->ArgsProduct({{1, 8}, {3, 64}, {32, 64}})

#define SHUFFLE_2D_THREADPOOL_SIZES \
  ->Args({256, 256, 1})->Args({256, 256, 2})->Args({256, 256, 4}) \
  ->Args({256, 256, 8})->Args({256, 256, 12})->Args({256, 256, 16}) \
  ->Args({512, 512, 1})->Args({512, 512, 2})->Args({512, 512, 4}) \
  ->Args({512, 512, 8})->Args({512, 512, 12})->Args({512, 512, 16}) \
  ->Args({724, 724, 1})->Args({724, 724, 2})->Args({724, 724, 4}) \
  ->Args({724, 724, 8})->Args({724, 724, 12})->Args({724, 724, 16}) \
  ->Args({1024, 1024, 1})->Args({1024, 1024, 2})->Args({1024, 1024, 4}) \
  ->Args({1024, 1024, 8})->Args({1024, 1024, 12})->Args({1024, 1024, 16}) \
  ->Args({2048, 2048, 1})->Args({2048, 2048, 2})->Args({2048, 2048, 4}) \
  ->Args({2048, 2048, 8})->Args({2048, 2048, 12})->Args({2048, 2048, 16})

// {batch, channels, h, threads}: pure Cartesian product.
#define SHUFFLE_4D_THREADPOOL_SIZES ->ArgsProduct({{1, 8}, {64}, {32, 64}, {1, 2, 4, 8, 12, 16}})

#define SHUFFLE_3D_ROWMAJOR_THREADPOOL_SIZES \
  ->ArgsProduct({{1024}, {1024}, {8}, {1}, {1, 2, 4, 8, 12, 16}}) \
  ->ArgsProduct({{8}, {10}, {32768}, {0}, {1, 2, 4, 8, 12, 16}}) \
  ->ArgsProduct({{2}, {3}, {262144}, {0}, {1, 2, 4, 8, 12, 16}})

#define SHUFFLE_BATCH2D_THREADPOOL_SIZES ->ArgsProduct({{5, 9}, {512}, {512}, {1, 2, 4, 8, 12, 16}})
// clang-format on

BENCHMARK(BM_Shuffle2D) SHUFFLE_2D_SIZES;
BENCHMARK_TEMPLATE(BM_Shuffle2D_Typed, double) SHUFFLE_2D_SIZES->Args({6, 4096})->Args({4096, 6});
BENCHMARK_TEMPLATE(BM_Shuffle2D_Typed, uint8_t) SHUFFLE_2D_WIDTH_SIZES;
BENCHMARK_TEMPLATE(BM_Shuffle2D_Typed, uint16_t) SHUFFLE_2D_WIDTH_SIZES;
BENCHMARK_TEMPLATE(BM_Shuffle2D_Typed, uint32_t) SHUFFLE_2D_WIDTH_SIZES;
BENCHMARK_TEMPLATE(BM_Shuffle2D_Typed, int64_t) SHUFFLE_2D_WIDTH_SIZES;
BENCHMARK_TEMPLATE(BM_Shuffle2D_Typed, std::complex<double>) SHUFFLE_2D_WIDTH_SIZES;
BENCHMARK_TEMPLATE(BM_Shuffle4D_SwapHW_Typed, uint8_t) SHUFFLE_4D_WORD_SIZES;
BENCHMARK_TEMPLATE(BM_Shuffle4D_SwapHW_Typed, uint16_t) SHUFFLE_4D_WORD_SIZES;
BENCHMARK_TEMPLATE(BM_Shuffle4D_SwapHW_Typed, float) SHUFFLE_4D_WORD_SIZES;
BENCHMARK(BM_ShuffleIdentity) SHUFFLE_2D_SIZES;
BENCHMARK(BM_Shuffle3D) SHUFFLE_3D_SIZES;
BENCHMARK(BM_ShuffleExprInnerPreserved) SHUFFLE_3D_SIZES;
BENCHMARK(BM_ShuffleExprInnerShuffled) SHUFFLE_3D_SIZES;
BENCHMARK(BM_ShuffleWrite) SHUFFLE_3D_SIZES;
BENCHMARK(BM_Shuffle4D_NCHW_to_NHWC) SHUFFLE_4D_SIZES;
BENCHMARK(BM_ShuffleSmallMatrixBatch)->ArgsProduct({{65536}, {2, 3, 4}}) SHUFFLE_SMALL_SIZES;
BENCHMARK_TEMPLATE(BM_ShuffleSmallMatrixBatch_Typed, uint8_t) SHUFFLE_SMALL_SIZES;
BENCHMARK_TEMPLATE(BM_ShuffleSmallMatrixBatch_Typed, uint16_t) SHUFFLE_SMALL_SIZES;
BENCHMARK_TEMPLATE(BM_ShuffleSmallMatrixBatch_Typed, std::complex<double>)->ArgsProduct({{16}, {5, 6, 7, 8, 9}});
BENCHMARK_TEMPLATE(BM_ShuffleChannels, uint8_t) SHUFFLE_CHANNEL_SIZES;
BENCHMARK_TEMPLATE(BM_ShuffleChannels, uint16_t) SHUFFLE_CHANNEL_SIZES;
BENCHMARK_TEMPLATE(BM_ShuffleChannels, float) SHUFFLE_CHANNEL_SIZES;
BENCHMARK(BM_Shuffle2D_ThreadPool) SHUFFLE_2D_THREADPOOL_SIZES->UseRealTime();
BENCHMARK_TEMPLATE(BM_Shuffle2D_ThreadPool_Typed, double) SHUFFLE_2D_THREADPOOL_SIZES->UseRealTime();
BENCHMARK(BM_Shuffle4D_NCHW_to_NHWC_ThreadPool) SHUFFLE_4D_THREADPOOL_SIZES->UseRealTime();
BENCHMARK(BM_Shuffle3D_RowMajor_ThreadPool) SHUFFLE_3D_ROWMAJOR_THREADPOOL_SIZES->UseRealTime();
BENCHMARK(BM_ShuffleBatch2D_ThreadPool) SHUFFLE_BATCH2D_THREADPOOL_SIZES->UseRealTime();
