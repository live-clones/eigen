// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifdef __clang__
#pragma clang diagnostic push
#if __has_warning("-Wimplicit-int-float-conversion")
#pragma clang diagnostic error "-Wimplicit-int-float-conversion"
#endif
// Bypass Eigen's warning suppression while parsing the headers for this regression.
#define EIGEN_WARNINGS_DISABLED
#endif
#include "main.h"
#include <Eigen/Core>
#ifdef __clang__
#undef EIGEN_WARNINGS_DISABLED
#endif

template <typename Scalar, typename Integer>
void scalar_constant_conversion() {
  using ArrayType = Array<Scalar, Dynamic, 1>;
  ArrayType input = ArrayType::LinSpaced(19, Scalar(1), Scalar(2));
  ArrayType result(input.size());
  ArrayType expected(input.size());
  const Integer values[] = {Integer(7), (std::numeric_limits<Integer>::max)()};
  for (Integer value : values) {
    const Scalar converted = static_cast<Scalar>(value);
    result = value * input;
    VERIFY((result == converted * input).all());
    result = input * value;
    VERIFY((result == input * converted).all());
    // Materialize both quotients because ARMv7 NEON packet division can round differently from scalar division.
    result = value / input;
    expected = converted / input;
    VERIFY((result == expected).all());
    result = input / value;
    expected = input / converted;
    VERIFY((result == expected).all());
    result = value + input;
    VERIFY((result == converted + input).all());
    result = input + value;
    VERIFY((result == input + converted).all());
    result = value - input;
    VERIFY((result == converted - input).all());
    result = input - value;
    VERIFY((result == input - converted).all());
  }

  input.setConstant(Scalar(2));
  result = input.pow(Integer(3));
  VERIFY((result == Scalar(8)).all());
  result = input.pow(Integer(-3));
  VERIFY((result == Scalar(0.125)).all());
  input.setConstant(Scalar(-1));
  result = input.pow((std::numeric_limits<Integer>::max)());
  VERIFY((result == input).all());
}

struct ConversionSource {
  operator short() const { return 2; }
  explicit operator double() const { return 3.0; }
};

struct ConversionTarget {
  ConversionTarget() = default;
  explicit ConversionTarget(int) {}
};

void custom_constant_conversion() {
  // An explicit cast of a custom source would choose its explicit operator double instead.
  internal::scalar_constant_op<double> constant(ConversionSource{});
  VERIFY_IS_EQUAL(constant(), 2.0);
  STATIC_CHECK((!std::is_constructible<internal::scalar_constant_op<ConversionTarget>, int>::value));
  constexpr internal::scalar_constant_op<float> integer_constant(7);
  STATIC_CHECK(integer_constant() == 7.0f);
}

EIGEN_DECLARE_TEST(scalar_constant_conversion) {
  scalar_constant_conversion<float, int>();
  scalar_constant_conversion<double, std::int64_t>();
  custom_constant_conversion();
  int identity = 7;
  VERIFY_IS_EQUAL(internal::redux_identity_value<std::complex<float>>(identity), std::complex<float>(7.0f));
  const Index integer = 7;
  const Array<float, 2, 2> constant(integer);
  VERIFY((constant == 7.0f).all());
  const Matrix<std::complex<float>, 1, 1> singleton(integer);
  VERIFY_IS_EQUAL(singleton(0), std::complex<float>(7.0f));
  const Matrix<std::complex<float>, Dynamic, 1> empty(0);
  VERIFY_IS_EQUAL(empty.sum(), std::complex<float>(0.0f));
  VERIFY_IS_EQUAL(empty.prod(), std::complex<float>(1.0f));
  const Matrix<std::complex<float>, 0, 1> fixed_empty;
  VERIFY_IS_EQUAL(fixed_empty.sum(), std::complex<float>(0.0f));
}

#ifdef __clang__
#pragma clang diagnostic pop
#endif
