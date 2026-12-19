// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// EIGEN_SUFFIXES;1;2;3;4;5;6;7

// Verify that throw_std_bad_alloc() and EIGEN_THROW_X avoid ::operator new and std::abort() during simulated SYCL and
// SPIR/SPIR-V device compilation, preserve host -fno-exceptions std::new_handler semantics, and keep CUDA/HIP host
// passes that predefine __SPIR__/__SPIRV__ offload macros on the host path.
#if defined(EIGEN_TEST_PART_1)
#ifndef __SYCL_DEVICE_ONLY__
#define __SYCL_DEVICE_ONLY__  // NOLINT(bugprone-reserved-identifier): simulate the compiler's device pass.
#endif
#elif defined(EIGEN_TEST_PART_2)
#ifndef __SPIRV__
#define __SPIRV__  // NOLINT(bugprone-reserved-identifier): simulate the compiler's device pass.
#endif
#elif defined(EIGEN_TEST_PART_3)
#ifndef __SPIR__
#define __SPIR__  // NOLINT(bugprone-reserved-identifier): simulate the compiler's device pass.
#endif
#ifndef EIGEN_NO_DEBUG
#define EIGEN_NO_DEBUG
#endif
#elif defined(EIGEN_TEST_PART_4)
#ifndef EIGEN_NO_DEBUG
#define EIGEN_NO_DEBUG
#endif
#elif defined(EIGEN_TEST_PART_5)
#ifndef __HIP__
#define __HIP__ 1  // NOLINT(bugprone-reserved-identifier): simulate Clang's HIP host pass.
#endif
#ifndef __SPIRV__
#define __SPIRV__ 1  // NOLINT(bugprone-reserved-identifier): simulate an offload target macro on the host pass.
#endif
#elif defined(EIGEN_TEST_PART_6)
#ifndef __HIP__
#define __HIP__ 1  // NOLINT(bugprone-reserved-identifier): simulate Clang's HIP host pass.
#endif
#ifndef __SPIRV__
#define __SPIRV__ 1  // NOLINT(bugprone-reserved-identifier): simulate an offload target macro on the host pass.
#endif
#ifndef EIGEN_NO_DEBUG
#define EIGEN_NO_DEBUG
#endif
#elif defined(EIGEN_TEST_PART_7)
#ifndef __CUDA__
#define __CUDA__ 1  // NOLINT(bugprone-reserved-identifier): simulate Clang's CUDA host pass.
#endif
#ifndef __SPIR__
#define __SPIR__ 1  // NOLINT(bugprone-reserved-identifier): simulate an offload target macro on the host pass.
#endif
#endif

#include <Eigen/Core>

#include <cstdlib>
#include <cstring>
#include <new>

#if defined(EIGEN_TEST_PART_1) && !defined(EIGEN_NO_DEBUG)
#error SYCL device compilation must enable EIGEN_NO_DEBUG
#endif

#if defined(EIGEN_TEST_PART_1) || defined(EIGEN_TEST_PART_2) || defined(EIGEN_TEST_PART_3)
#ifdef EIGEN_EXCEPTIONS
#error Device compilation must disable EIGEN_EXCEPTIONS
#endif
#if !EIGEN_INTERNAL_DEVICE_COMPILE_PHASE
#error Expected device compilation phase to be active
#endif
static void fail_new_handler() { std::abort(); }
#elif defined(EIGEN_TEST_PART_4) || defined(EIGEN_TEST_PART_6)
#if EIGEN_INTERNAL_DEVICE_COMPILE_PHASE
#error Expected host compilation phase
#endif
#if !defined(EIGEN_EXCEPTIONS) && !defined(__SANITIZE_ADDRESS__) && !__has_feature(address_sanitizer) &&     \
    !defined(__SANITIZE_THREAD__) && !__has_feature(thread_sanitizer) && !__has_feature(memory_sanitizer) && \
    !__has_feature(hwaddress_sanitizer)
#define EIGEN_TEST_CHECK_NEW_HANDLER 1
static void pass_new_handler() { std::_Exit(0); }
#endif
#elif defined(EIGEN_TEST_PART_5) || defined(EIGEN_TEST_PART_7)
#if EIGEN_INTERNAL_DEVICE_COMPILE_PHASE
#error Expected host compilation phase
#endif
#if (defined(_CPPUNWIND) || defined(__EXCEPTIONS)) && !defined(EIGEN_USE_SYCL) && !defined(EIGEN_EXCEPTIONS)
#error Host compilation pass with offload target macro must keep EIGEN_EXCEPTIONS
#endif
#endif

int main() {
#if defined(EIGEN_TEST_PART_1) || defined(EIGEN_TEST_PART_2) || defined(EIGEN_TEST_PART_3)
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW_X(std::bad_alloc())), "((void)0)") != 0) return 1;
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW), "((void)0)") != 0) return 2;
  std::set_new_handler(fail_new_handler);
  Eigen::internal::throw_std_bad_alloc();
  EIGEN_THROW_X(std::bad_alloc());
  EIGEN_THROW;
  return 0;
#elif defined(EIGEN_TEST_PART_4) || defined(EIGEN_TEST_PART_6)
#ifndef EIGEN_EXCEPTIONS
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW_X(std::bad_alloc())), "std::abort()") != 0) return 1;
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW), "std::abort()") != 0) return 2;
#ifdef EIGEN_TEST_CHECK_NEW_HANDLER
  std::set_new_handler(pass_new_handler);
  Eigen::internal::throw_std_bad_alloc();
  return 3;
#endif
#endif
  return 0;
#elif defined(EIGEN_TEST_PART_5) || defined(EIGEN_TEST_PART_7)
#ifdef EIGEN_EXCEPTIONS
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW), "throw") != 0) return 1;
  try {
    Eigen::internal::throw_std_bad_alloc();
    return 2;
  } catch (const std::bad_alloc&) {
  }
#else
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW_X(std::bad_alloc())), "std::abort()") != 0) return 1;
  if (std::strcmp(EIGEN_MAKESTRING(EIGEN_THROW), "std::abort()") != 0) return 2;
#endif
  return 0;
#else
  return 0;
#endif
}
