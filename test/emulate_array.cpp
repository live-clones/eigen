// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_AVOID_STL_ARRAY
#define EIGEN_AVOID_STL_ARRAY
#endif

#include <array>
#include <cstddef>
#include <cstring>
#include <new>
#include <type_traits>

#include "main.h"

#include <Eigen/Core>

namespace {

struct NoDefault {
  int value;
  explicit NoDefault(int v) : value(v) {}
};

// Non-copyable so empty-brace initialization cannot instantiate array(std::initializer_list<T>) or array(const T&).
struct NonCopyable {
  int value;
  NonCopyable() = default;
  NonCopyable(const NonCopyable&) = delete;
  NonCopyable(NonCopyable&&) = delete;
  NonCopyable& operator=(const NonCopyable&) = delete;
  NonCopyable& operator=(NonCopyable&&) = delete;
};

struct TrivialPair {
  int first;
  double second;
};

struct WithDefaultMember {
  int uninit;
  int preset = 7;
};

template <typename T, std::size_t N>
void check_scalar_value_init() {
  using Arr = Eigen::array<T, N>;
  static_assert(std::is_trivially_default_constructible<Arr>::value,
                "Emulated array should be trivially default-constructible for trivial T");
  static_assert(std::is_trivially_copyable<Arr>::value, "Emulated array should be trivially copyable for trivial T");
  static_assert(std::is_nothrow_default_constructible<Arr>::value,
                "Emulated array should be nothrow default-constructible for trivial T");

  alignas(Arr) unsigned char storage[sizeof(Arr)];

  std::memset(storage, 0xAA, sizeof(storage));
  Arr* braced = ::new (static_cast<void*>(storage)) Arr{};
  for (std::size_t i = 0; i < N; ++i) {
    VERIFY((*braced)[i] == T());
  }
  braced->~Arr();

  std::memset(storage, 0xAA, sizeof(storage));
  Arr* paren = ::new (static_cast<void*>(storage)) Arr();
  for (std::size_t i = 0; i < N; ++i) {
    VERIFY((*paren)[i] == T());
  }
  paren->~Arr();

  const Arr const_braced{};
  const Arr copy_list = {};
  const Arr temp_paren = Arr();
  for (std::size_t i = 0; i < N; ++i) {
    VERIFY(const_braced[i] == T());
    VERIFY(copy_list[i] == T());
    VERIFY(temp_paren[i] == T());
  }
}

void test_emulate_array_value_init() {
  static_assert(!std::is_same<Eigen::array<int, 3>, std::array<int, 3>>::value,
                "EIGEN_AVOID_STL_ARRAY must select the emulated Eigen::array");
  static_assert(!std::is_same<Eigen::array<int, 0>, std::array<int, 0>>::value,
                "EIGEN_AVOID_STL_ARRAY must select the emulated zero-size Eigen::array");
  static_assert(!std::is_default_constructible<Eigen::array<NoDefault, 2>>::value,
                "Emulated array must not be default-constructible when T is not");
  static_assert(std::is_trivially_default_constructible<Eigen::array<NonCopyable, 2>>::value,
                "Emulated array of trivially default-constructible non-copyable T should stay trivial to default-init");
  static_assert(std::is_trivially_copy_constructible<Eigen::array<int, 3>>::value,
                "Emulated array copy construction must remain trivial for trivial T");
  static_assert(std::is_trivially_move_constructible<Eigen::array<int, 3>>::value,
                "Emulated array move construction must remain trivial for trivial T");
  static_assert(std::is_trivially_destructible<Eigen::array<int, 3>>::value,
                "Emulated array destruction must remain trivial for trivial T");

  check_scalar_value_init<int, 1>();
  check_scalar_value_init<int, 2>();
  check_scalar_value_init<int, 3>();
  check_scalar_value_init<int, 8>();
  check_scalar_value_init<int, 9>();
  check_scalar_value_init<Index, 4>();
  check_scalar_value_init<double, 3>();
  check_scalar_value_init<bool, 4>();
  check_scalar_value_init<const int*, 2>();

  // Empty braces select the defaulted default constructor rather than array(std::initializer_list<T>).
  {
    using Arr = Eigen::array<NonCopyable, 3>;
    alignas(Arr) unsigned char storage[sizeof(Arr)];
    std::memset(storage, 0xAA, sizeof(storage));
    Arr* braced = ::new (static_cast<void*>(storage)) Arr{};
    for (std::size_t i = 0; i < 3; ++i) VERIFY_IS_EQUAL((*braced)[i].value, 0);
    braced->~Arr();

    std::memset(storage, 0xAA, sizeof(storage));
    Arr* paren = ::new (static_cast<void*>(storage)) Arr();
    for (std::size_t i = 0; i < 3; ++i) VERIFY_IS_EQUAL((*paren)[i].value, 0);
    paren->~Arr();
  }

  // Nested arrays, trivial structs, and structs with mixed uninitialized and defaulted members.
  {
    using Nested = Eigen::array<Eigen::array<int, 2>, 3>;
    alignas(Nested) unsigned char storage[sizeof(Nested)];
    std::memset(storage, 0xAA, sizeof(storage));
    Nested* p = ::new (static_cast<void*>(storage)) Nested{};
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 2; ++j) VERIFY_IS_EQUAL((*p)[i][j], 0);
    }
    p->~Nested();
  }
  {
    using Pairs = Eigen::array<TrivialPair, 2>;
    alignas(Pairs) unsigned char storage[sizeof(Pairs)];
    std::memset(storage, 0xAA, sizeof(storage));
    Pairs* p = ::new (static_cast<void*>(storage)) Pairs{};
    for (std::size_t i = 0; i < 2; ++i) {
      VERIFY_IS_EQUAL((*p)[i].first, 0);
      VERIFY_IS_EQUAL((*p)[i].second, 0.0);
    }
    p->~Pairs();
  }
  {
    using Mixed = Eigen::array<WithDefaultMember, 2>;
    alignas(Mixed) unsigned char storage[sizeof(Mixed)];
    std::memset(storage, 0xAA, sizeof(storage));
    Mixed* p = ::new (static_cast<void*>(storage)) Mixed{};
    for (std::size_t i = 0; i < 2; ++i) {
      VERIFY_IS_EQUAL((*p)[i].uninit, 0);
      VERIFY_IS_EQUAL((*p)[i].preset, 7);
    }
    p->~Mixed();
  }
  {
    struct Holder {
      Eigen::array<int, 3> values;
    };
    alignas(Holder) unsigned char storage[sizeof(Holder)];
    std::memset(storage, 0xAA, sizeof(storage));
    Holder* p = ::new (static_cast<void*>(storage)) Holder{};
    for (std::size_t i = 0; i < 3; ++i) VERIFY_IS_EQUAL(p->values[i], 0);
    p->~Holder();
  }

  // Zero-size specialization stays const-default-constructible and zero-initializes its dummy member.
  {
    using Empty = Eigen::array<int, 0>;
    const Empty const_default;
    const Empty const_braced{};
    VERIFY_IS_EQUAL(const_default.size(), std::size_t(0));
    VERIFY_IS_EQUAL(const_braced.size(), std::size_t(0));

    alignas(Empty) unsigned char storage[sizeof(Empty)];
    std::memset(storage, 0xAA, sizeof(storage));
    Empty* braced = ::new (static_cast<void*>(storage)) Empty{};
    VERIFY_IS_EQUAL(braced->size(), std::size_t(0));
    for (std::size_t i = 0; i < sizeof(Empty); ++i) VERIFY_IS_EQUAL(storage[i], static_cast<unsigned char>(0));
    braced->~Empty();

    std::memset(storage, 0xAA, sizeof(storage));
    Empty* paren = ::new (static_cast<void*>(storage)) Empty();
    VERIFY_IS_EQUAL(paren->size(), std::size_t(0));
    for (std::size_t i = 0; i < sizeof(Empty); ++i) VERIFY_IS_EQUAL(storage[i], static_cast<unsigned char>(0));
    paren->~Empty();
  }

  // Explicit element initialization and default initialization remain usable.
  {
    const Eigen::array<int, 1> one{5};
    const Eigen::array<int, 3> three{1, 2, 3};
    const Eigen::array<int, 9> nine{1, 2, 3, 4, 5, 6, 7, 8, 9};
    VERIFY_IS_EQUAL(one[0], 5);
    VERIFY_IS_EQUAL(three[0], 1);
    VERIFY_IS_EQUAL(three[2], 3);
    VERIFY_IS_EQUAL(nine[0], 1);
    VERIFY_IS_EQUAL(nine[8], 9);

    Eigen::array<int, 3> assigned;
    assigned[0] = 4;
    assigned[1] = 5;
    assigned[2] = 6;
    VERIFY_IS_EQUAL(assigned[0], 4);
    VERIFY_IS_EQUAL(assigned[1], 5);
    VERIFY_IS_EQUAL(assigned[2], 6);
  }
}

}  // namespace

EIGEN_DECLARE_TEST(emulate_array) { CALL_SUBTEST(test_emulate_array_value_init()); }
