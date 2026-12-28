// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// ArrayBase::madd() must follow the packets, not this macro. The two disagree on a target without FMA.
#undef EIGEN_SCALAR_MADD_USE_FMA
#define EIGEN_SCALAR_MADD_USE_FMA 1

#include "main.h"
#include "random_for_arithmetic.h"
#include "AnnoyingScalar.h"

// Argument-dependent lookup finds this one for AnnoyingScalar. Eigen must not call it.
template <typename T>
T pmadd(const T&, const T&, const T&) {
  return T(-1);
}

// The documented rounding. The build turns contraction off.
template <typename T>
T madd_ref(const T& a, const T& b, const T& c) {
  return internal::madd_is_fused<T>::value ? numext::fma(a, b, c) : T(a * b + c);
}
half madd_ref(const half& a, const half& b, const half& c) {
  return internal::madd_is_fused<half>::value ? numext::fma(a, b, c) : half(float(a) * float(b) + float(c));
}
bfloat16 madd_ref(const bfloat16& a, const bfloat16& b, const bfloat16& c) {
  return bfloat16(madd_ref(float(a), float(b), float(c)));
}

// Every coefficient has the documented rounding, in the packets and in the scalar tail of a fixed size.
template <typename T>
void madd_rounding_test() {
  STATIC_CHECK((internal::madd_is_fused<T>::value || !internal::has_fast_fma<T>::value));
  const T zero(0), one(1), two(2), eps = NumTraits<T>::epsilon();
  const T inf = NumTraits<T>::infinity(), nan = NumTraits<T>::quiet_NaN();
  const T big = numext::ldexp(one, std::numeric_limits<T>::max_exponent - 1);
  const T cases[][3] = {
      // One rounding differs from two in each of these for some type. The last two are ties of half and bfloat16 after
      // rounding to float.
      {one + eps, one - eps, -one},
      {big, two, T(-1.5f) * big},
      {T(33.f / 32), T(65.f / 64), T(std::ldexp(1.f, -24))},
      {T(17.f / 16), T(17.f / 16), T(std::ldexp(1.f, -30))},
      {-zero, zero, -zero},
      {-zero, zero, zero},
      {inf, two, one},
      {one, two, -inf},
      {inf, two, -inf},
      {inf, zero, one},
      {nan, one, one},
      {one, nan, one},
      {one, one, nan}};
  constexpr int Size = 2 * internal::packet_traits<T>::size + 1;
  using Fixed = Array<T, Size, 1>;
  using Runtime = Array<T, Dynamic, 1>;
  for (const auto& t : cases) {
    const Fixed a = Fixed::Constant(t[0]), b = Fixed::Constant(t[1]), c = Fixed::Constant(t[2]);
    const Fixed results[] = {a.madd(b, c), a.madd(t[1], c), Runtime(a).madd(Runtime(b), Runtime(c))};
    const T expected = madd_ref(t[0], t[1], t[2]);
    for (const Fixed& result : results) {
      for (const T& x : result) VERIFY_IS_EQUAL(test::ulp_distance(x, expected), uint64_t(0));
    }
  }
}

template <typename T>
void madd_value_test() {
  using ArrayType = Array<T, Dynamic, Dynamic>;
  const ArrayType a = random_for_arithmetic<ArrayType>(5, 7), b = random_for_arithmetic<ArrayType>(5, 7);
  ArrayType c = random_for_arithmetic<ArrayType>(5, 7);
  const ArrayType ref = a * b + c, scalar_ref = a * b(0) + c;
  VERIFY_IS_APPROX(a.madd(b(0), c), scalar_ref);
  VERIFY_IS_APPROX(Eigen::madd(a, b(0), c), scalar_ref);
  VERIFY_IS_APPROX(Eigen::madd(a, b, c), ref);
  c = a.madd(b, c);
  VERIFY_IS_APPROX(c, ref);
}

EIGEN_DECLARE_TEST(array_madd) {
  AnnoyingScalar::dont_throw = true;
  // Excess precision, as in x87 registers, rounds the scalar coefficients differently.
  EIGEN_IF_CONSTEXPR (FLT_EVAL_METHOD == 0 || FLT_EVAL_METHOD == 16) {
    CALL_SUBTEST(madd_rounding_test<float>());
    CALL_SUBTEST(madd_rounding_test<double>());
    CALL_SUBTEST(madd_rounding_test<half>());
    CALL_SUBTEST(madd_rounding_test<bfloat16>());
  }
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST(madd_value_test<float>());
    CALL_SUBTEST(madd_value_test<long double>());
    CALL_SUBTEST(madd_value_test<int>());
    CALL_SUBTEST(madd_value_test<uint32_t>());
    CALL_SUBTEST(madd_value_test<std::complex<float>>());
    CALL_SUBTEST(madd_value_test<AnnoyingScalar>());
  }
}
