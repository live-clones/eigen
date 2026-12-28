// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <cfloat>
#include "main.h"
#include "random_for_arithmetic.h"

// a * b + c as a scalar loop computes it. Packets must round a real result the same way when FLT_EVAL_METHOD == 0.
template <typename A, typename B, typename C>
Array<typename A::Scalar, Dynamic, Dynamic> madd_reference(const A& a, const B& b, const C& c) {
  const internal::scalar_madd_op<typename A::Scalar> op;
  Array<typename A::Scalar, Dynamic, Dynamic> ref(a.rows(), a.cols());
  for (Index j = 0; j < a.cols(); ++j) {
    for (Index i = 0; i < a.rows(); ++i) ref(i, j) = op(a.coeff(i, j), b.coeff(i, j), c.coeff(i, j));
  }
  return ref;
}

// Complex packets may use fused instructions where the scalar path does not, and nonzero FLT_EVAL_METHOD permits wider
// intermediate precision in scalar floating-point lanes than in packets (for example, x87 alongside SSE2).
template <typename Scalar>
struct madd_uses_approx
    : internal::bool_constant<NumTraits<Scalar>::IsComplex || (!NumTraits<Scalar>::IsInteger && FLT_EVAL_METHOD != 0)> {
};

template <typename Result, typename Ref, std::enable_if_t<!madd_uses_approx<typename Ref::Scalar>::value, int> = 0>
void verify_madd(const Result& result, const Ref& ref, typename Ref::RealScalar /*scale*/) {
  VERIFY_IS_CWISE_EQUAL(result, ref);
}
template <typename Result, typename Ref, std::enable_if_t<madd_uses_approx<typename Ref::Scalar>::value, int> = 0>
void verify_madd(const Result& result, const Ref& ref, typename Ref::RealScalar scale) {
  VERIFY_IS_APPROX_SCALED(result, ref, scale);
}

template <typename A, typename B, typename C>
void check_madd(const A& a, const B& b, const C& c, const typename A::Scalar& s) {
  using Scalar = typename A::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Result = typename C::PlainObject;
  RealScalar scale(1), scale_s(1);
  EIGEN_IF_CONSTEXPR (madd_uses_approx<Scalar>::value) {
    scale += max_abs_coeff(a) * max_abs_coeff(b) + max_abs_coeff(c);
    scale_s += max_abs_coeff(a) * numext::abs(s) + max_abs_coeff(c);
  }
  const Result ref = madd_reference(a, b, c);
  const Result ref_s = madd_reference(a, C::PlainObject::Constant(a.rows(), a.cols(), s), c);
  verify_madd(Result(a.madd(b, c)), ref, scale);
  verify_madd(Result(Eigen::madd(a, b, c)), ref, scale);
  verify_madd(Result(a.madd(s, c)), ref_s, scale_s);
  verify_madd(Result(Eigen::madd(a, s, c)), ref_s, scale_s);
}

template <typename ArrayType>
void madd_test(Index rows, Index cols) {
  using Scalar = typename ArrayType::Scalar;
  const ArrayType a = random_for_arithmetic<ArrayType>(rows, cols);
  const ArrayType b = random_for_arithmetic<ArrayType>(rows, cols);
  const ArrayType c = random_for_arithmetic<ArrayType>(rows, cols);
  check_madd(a, b, c, random_scalar_for_arithmetic<Scalar>());
}

template <typename SrcScalar, typename AccScalar>
void widening_madd_test(Index rows, Index cols) {
  using SrcArray = Array<SrcScalar, Dynamic, Dynamic>;
  using AccArray = Array<AccScalar, Dynamic, Dynamic>;
  const SrcArray a = SrcArray::Random(rows, cols);
  const SrcArray b = SrcArray::Random(rows, cols);
  const AccArray c = AccArray::Random(rows, cols);
  const AccScalar s = static_cast<AccScalar>(internal::random<SrcScalar>());
  const AccArray wide_a = a.template cast<AccScalar>(), wide_b = b.template cast<AccScalar>();
  const typename NumTraits<AccScalar>::Real scale(3);
  verify_madd(AccArray(a.template cast<AccScalar>().madd(b.template cast<AccScalar>(), c)),
              AccArray(madd_reference(wide_a, wide_b, c)), scale);
  verify_madd(AccArray(a.template cast<AccScalar>().madd(s, c)),
              AccArray(madd_reference(wide_a, AccArray::Constant(rows, cols, s), c)), scale);
}

// Every loop shape: empty, scalar only, packets with and without a tail, and the accumulation in place.
template <typename Scalar>
void madd_sizes_test() {
  using ArrayType = Array<Scalar, Dynamic, 1>;
  constexpr Index P = internal::packet_traits<Scalar>::size;
  for (Index size : {Index(0), Index(1), P - 1, P, P + 1, 2 * P - 1, 2 * P, 2 * P + 1, 4 * P + 1}) {
    const ArrayType a = ArrayType::Random(size), b = ArrayType::Random(size), c = ArrayType::Random(size);
    const ArrayType ref = madd_reference(a, b, c);
    ArrayType acc = c;
    acc = a.madd(b, acc);
    verify_madd(acc, ref, Scalar(3));
  }
}

template <typename Scalar>
struct MaddCase {
  Scalar a, b, c, expected;
};

// Each case fills the packets and the tail. A fixed size and a direct scalar call cover the scalar path even where a
// dynamic tail uses masked packets.
template <typename Scalar, std::size_t N>
void check_madd_cases(const MaddCase<Scalar> (&cases)[N]) {
  constexpr int Size = 2 * internal::packet_traits<Scalar>::size + 1;
  using DynamicArray = Array<Scalar, Dynamic, 1>;
  using FixedArray = Array<Scalar, Size, 1>;
  const internal::scalar_madd_op<Scalar> op;
  for (const MaddCase<Scalar>& t : cases) {
    const DynamicArray a = DynamicArray::Constant(Size, t.a);
    const DynamicArray b = DynamicArray::Constant(Size, t.b);
    const DynamicArray c = DynamicArray::Constant(Size, t.c);
    const DynamicArray dynamic_result = a.madd(b, c);
    const FixedArray fixed_result = FixedArray(a).madd(FixedArray(b), FixedArray(c));
    const Scalar scalar_result = op(t.a, t.b, t.c);
    if ((numext::isnan)(t.expected)) {
      VERIFY((numext::isnan)(scalar_result));
      for (Index i = 0; i < Size; ++i) VERIFY((numext::isnan)(dynamic_result(i)) && (numext::isnan)(fixed_result(i)));
    } else {
      VERIFY(test::biteq(scalar_result, t.expected));
      for (Index i = 0; i < Size; ++i) {
        VERIFY(test::biteq(dynamic_result(i), t.expected));
        VERIFY(test::biteq(fixed_result(i), t.expected));
      }
    }
  }
}

template <typename Scalar>
void madd_special_values_test() {
  const Scalar inf = NumTraits<Scalar>::infinity(), nan = NumTraits<Scalar>::quiet_NaN();
  const Scalar zero(0), one(1), two(2);
  const MaddCase<Scalar> cases[] = {{-zero, zero, -zero, -zero}, {-zero, zero, zero, zero}, {inf, two, one, inf},
                                    {-inf, two, one, -inf},      {one, two, -inf, -inf},    {inf, two, -inf, nan},
                                    {inf, zero, one, nan},       {nan, one, one, nan},      {one, nan, one, nan},
                                    {one, one, nan, nan}};
  check_madd_cases(cases);
}

#if EIGEN_COMP_GNUC
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif
template <typename Scalar>
struct packet_madd_is_fused : internal::is_fused_madd<typename internal::packet_traits<Scalar>::type> {};
#if EIGEN_COMP_GNUC
#pragma GCC diagnostic pop
#endif

// a * b + c with one rounding differs from two in both cases: it keeps the rounding error of the product, and it does
// not overflow when the product alone does.
template <typename Scalar>
void madd_rounding_test() {
  constexpr bool Vectorized = internal::packet_traits<Scalar>::Vectorizable && (ActualPacketAccessBit != 0u);
  constexpr bool Fused =
      std::conditional_t<Vectorized, packet_madd_is_fused<Scalar>, internal::scalar_madd_uses_fma<Scalar>>::value;
  // Without packets or explicit scalar FMA, a compiler without -ffp-contract=off may contract the scalar expression.
  EIGEN_IF_CONSTEXPR (!Vectorized && !Fused) return;
  const Scalar one(1), eps = NumTraits<Scalar>::epsilon();
  const Scalar big = numext::ldexp(one, std::numeric_limits<Scalar>::max_exponent - 1);
  const MaddCase<Scalar> cases[] = {
      {one + eps, one - eps, -one, Fused ? Scalar(-eps * eps) : Scalar(0)},
      {big, Scalar(2), Scalar(-1.5) * big, Fused ? Scalar(big / Scalar(2)) : NumTraits<Scalar>::infinity()}};
  check_madd_cases(cases);
}

template <>
void madd_rounding_test<half>() {
  // With one rounding, 2145/2048 + 2^-24 rounds up. Through float it rounds to 2145/2048, a midpoint, and then to even.
  constexpr bool Native = packet_madd_is_fused<half>::value;
  const half eps = NumTraits<half>::epsilon();
  const MaddCase<half> cases[] = {
      {half(33.f / 32), half(65.f / 64), half(std::ldexp(1.f, -24)), half(Native ? 1073.f / 1024 : 1072.f / 1024)},
      // The product is not rounded to half.
      {half(1) + eps, half(1) - eps, half(-1), half(-std::ldexp(1.f, -20))},
      {half(32768.f), half(2), half(-49152.f), half(16384.f)}};
  check_madd_cases(cases);
}

template <>
void madd_rounding_test<bfloat16>() {
  const bfloat16 eps = NumTraits<bfloat16>::epsilon();
  const MaddCase<bfloat16> cases[] = {
      // The sum rounds to float, here to the midpoint 289/256, and then to even.
      {bfloat16(17.f / 16), bfloat16(17.f / 16), bfloat16(std::ldexp(1.f, -30)), bfloat16(144.f / 128)},
      // The product is not rounded to bfloat16.
      {bfloat16(1) + eps, bfloat16(1) - eps, bfloat16(-1), bfloat16(-std::ldexp(1.f, -14))}};
  check_madd_cases(cases);

  // The product can overflow in float.
  constexpr bool Vectorized = internal::packet_traits<float>::Vectorizable && (ActualPacketAccessBit != 0u);
  constexpr bool Fused =
      std::conditional_t<Vectorized, packet_madd_is_fused<float>, internal::scalar_madd_uses_fma<float>>::value;
  EIGEN_IF_CONSTEXPR (!Vectorized && !Fused) return;
  const float big = std::ldexp(1.f, 127);
  const MaddCase<bfloat16> overflow[] = {
      {bfloat16(big), bfloat16(2), bfloat16(-1.5f * big), Fused ? bfloat16(big / 2) : NumTraits<bfloat16>::infinity()}};
  check_madd_cases(overflow);
}

template <typename SrcScalar, typename AccScalar>
void widening_madd_deterministic_test() {
  // The product of two SrcScalar is accumulated without rounding it to SrcScalar.
  Array<SrcScalar, 4, 1> fa = Array<SrcScalar, 4, 1>::Constant(SrcScalar(1.0f));
  Array<SrcScalar, 4, 1> fb = Array<SrcScalar, 4, 1>::Constant(SrcScalar(0.00025f));
  Array<AccScalar, 4, 1> acc = Array<AccScalar, 4, 1>::Constant(AccScalar(1.0f));
  for (int step = 0; step < 32; ++step) {
    acc = Eigen::madd(fa.template cast<AccScalar>(), fb.template cast<AccScalar>(), acc);
  }
  const AccScalar expected_acc = AccScalar(1.0f) + AccScalar(32) * static_cast<AccScalar>(SrcScalar(0.00025f));
  VERIFY_IS_APPROX(acc, (Array<AccScalar, 4, 1>::Constant(expected_acc)));

  // 300 * 300 overflows half, but not AccScalar.
  Array<SrcScalar, 19, 1> oa = Array<SrcScalar, 19, 1>::Constant(SrcScalar(300.0f));
  Array<AccScalar, 19, 1> oc = Array<AccScalar, 19, 1>::Constant(AccScalar(-89999.0f));
  VERIFY_IS_CWISE_EQUAL(Eigen::madd(oa.template cast<AccScalar>(), oa.template cast<AccScalar>(), oc).eval(),
                        (Array<AccScalar, 19, 1>::Constant(static_cast<AccScalar>(SrcScalar(300.0f)) *
                                                               static_cast<AccScalar>(SrcScalar(300.0f)) -
                                                           AccScalar(89999.0f))));
}

template <typename A, typename B, typename C, typename = void>
struct can_member_madd : std::false_type {};
template <typename A, typename B, typename C>
struct can_member_madd<
    A, B, C, decltype(void(std::declval<const A&>().madd(std::declval<const B&>(), std::declval<const C&>())))>
    : std::true_type {};

template <typename A, typename B, typename C, typename = void>
struct can_global_madd : std::false_type {};
template <typename A, typename B, typename C>
struct can_global_madd<
    A, B, C, decltype(void(Eigen::madd(std::declval<const A&>(), std::declval<const B&>(), std::declval<const C&>())))>
    : std::true_type {};

void madd_requires_matching_scalars() {
  STATIC_CHECK((can_member_madd<ArrayXf, ArrayXf, ArrayXf>::value));
  STATIC_CHECK((can_global_madd<ArrayXf, ArrayXf, ArrayXf>::value));
  STATIC_CHECK((can_member_madd<ArrayXf, float, ArrayXf>::value));
  STATIC_CHECK((can_global_madd<ArrayXf, float, ArrayXf>::value));
  // A scalar multiplier converts to the scalar type of the arrays.
  STATIC_CHECK((can_member_madd<ArrayXf, int, ArrayXf>::value));
  STATIC_CHECK((can_global_madd<ArrayXf, int, ArrayXf>::value));
  STATIC_CHECK((!can_member_madd<ArrayXd, ArrayXd, ArrayXf>::value));
  STATIC_CHECK((!can_global_madd<ArrayXd, ArrayXd, ArrayXf>::value));
  STATIC_CHECK((!can_member_madd<ArrayXf, ArrayXd, ArrayXd>::value));
  STATIC_CHECK((!can_global_madd<ArrayXf, ArrayXd, ArrayXd>::value));
  STATIC_CHECK((!can_member_madd<ArrayXf, ArrayXf, ArrayXd>::value));
  STATIC_CHECK((!can_global_madd<ArrayXf, ArrayXf, ArrayXd>::value));
  STATIC_CHECK((!can_member_madd<ArrayXcf, ArrayXcf, ArrayXcd>::value));
  STATIC_CHECK((!can_member_madd<ArrayX<half>, ArrayX<half>, ArrayXf>::value));
  STATIC_CHECK((!can_member_madd<ArrayX<int16_t>, ArrayX<int16_t>, ArrayXf>::value));
  STATIC_CHECK((!can_member_madd<ArrayX<int16_t>, ArrayX<int16_t>, ArrayX<int32_t>>::value));
  STATIC_CHECK((!can_member_madd<ArrayX<bool>, ArrayX<bool>, ArrayXf>::value));
  STATIC_CHECK((!can_member_madd<ArrayXi, ArrayXi, ArrayXcf>::value));
  STATIC_CHECK((!can_member_madd<ArrayXf, ArrayXf, ArrayXcf>::value));
  STATIC_CHECK((!can_member_madd<ArrayXf, float, ArrayXd>::value));
  STATIC_CHECK((!can_global_madd<ArrayXf, float, ArrayXd>::value));
  STATIC_CHECK((!can_member_madd<ArrayX<half>, half, ArrayXf>::value));
  STATIC_CHECK((!can_member_madd<ArrayX<int>, int, ArrayXf>::value));
#if defined(EIGEN_VECTORIZE_SSE2) && !defined(EIGEN_DONT_VECTORIZE)
  STATIC_CHECK((int(internal::evaluator<decltype(std::declval<const ArrayXf&>().cast<double>().madd(
                        std::declval<const ArrayXf&>().cast<double>(), std::declval<const ArrayXd&>()))>::Flags) &
                PacketAccessBit) != 0);
#endif
}

void madd_layouts_test() {
  const ArrayXXf empty00(0, 0), empty05(0, 5), empty50(5, 0);
  VERIFY_IS_EQUAL(empty00.madd(empty00, empty00).eval().size(), Index(0));
  VERIFY_IS_EQUAL(empty05.madd(empty05, empty05).eval().size(), Index(0));
  VERIFY_IS_EQUAL(empty50.madd(empty50, empty50).eval().size(), Index(0));

  using RowMajorArray = Array<float, Dynamic, Dynamic, RowMajor>;
  const RowMajorArray a = RowMajorArray::Random(5, 19), b = RowMajorArray::Random(5, 19);
  const RowMajorArray c = RowMajorArray::Random(5, 19);
  check_madd(a.block(1, 1, 3, 17), b.block(1, 1, 3, 17), c.block(1, 1, 3, 17), internal::random<float>());

  const ArrayXf raw_a = ArrayXf::Random(24), raw_b = ArrayXf::Random(24), raw_c = ArrayXf::Random(24);
  for (Index offset = 0; offset < 4; ++offset) {
    check_madd(Map<const ArrayXf>(raw_a.data() + offset, 19), Map<const ArrayXf>(raw_b.data() + offset, 19),
               Map<const ArrayXf>(raw_c.data() + offset, 19), internal::random<float>());
  }
}

namespace test_madd_adl {
struct AdlScalar {
  float v;
  AdlScalar() : v(0.0f) {}
  explicit AdlScalar(float x) : v(x) {}
  AdlScalar operator+(const AdlScalar& other) const { return AdlScalar(v + other.v); }
  AdlScalar operator*(const AdlScalar& other) const { return AdlScalar(v * other.v); }
};
// As specialized as internal::pmadd, so an unqualified call in Eigen is ambiguous or returns the wrong value.
template <typename T>
T pmadd(const T&, const T&, const T&) {
  return T(-1.0f);
}
}  // namespace test_madd_adl

namespace Eigen {
template <>
struct NumTraits<test_madd_adl::AdlScalar> : NumTraits<float> {
  using Real = test_madd_adl::AdlScalar;
  using NonInteger = test_madd_adl::AdlScalar;
  using Nested = test_madd_adl::AdlScalar;
};
}  // namespace Eigen

void madd_custom_scalar_test() {
  using test_madd_adl::AdlScalar;
  Array<AdlScalar, 4, 1> a, b, c;
  for (Index i = 0; i < 4; ++i) {
    a(i) = AdlScalar(static_cast<float>(i + 1));
    b(i) = AdlScalar(2.0f);
    c(i) = AdlScalar(0.5f * static_cast<float>(i));
  }
  const Array<AdlScalar, 4, 1> result = a.madd(b, c);
  for (Index i = 0; i < 4; ++i) VERIFY_IS_EQUAL(result(i).v, 2.0f + 2.5f * static_cast<float>(i));
}

template <typename Scalar>
void madd_floating_point_test() {
  // Excess scalar precision can keep wider intermediates in scalar lanes than in packets.
  EIGEN_IF_CONSTEXPR (FLT_EVAL_METHOD == 0) madd_rounding_test<Scalar>();
  madd_special_values_test<Scalar>();
  madd_sizes_test<Scalar>();
}

EIGEN_DECLARE_TEST(array_madd) {
  CALL_SUBTEST(madd_requires_matching_scalars());
  CALL_SUBTEST(madd_custom_scalar_test());
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST(madd_floating_point_test<float>());
    CALL_SUBTEST(madd_floating_point_test<double>());
    CALL_SUBTEST(madd_floating_point_test<half>());
    CALL_SUBTEST(madd_floating_point_test<bfloat16>());
    CALL_SUBTEST((madd_test<Array<float, 1, 1>>(1, 1)));
    CALL_SUBTEST((madd_test<Array<float, 4, 8>>(4, 8)));
    CALL_SUBTEST((madd_test<ArrayXXf>(19, 17)));
    CALL_SUBTEST((madd_test<Array44d>(4, 4)));
    CALL_SUBTEST((madd_test<Array<half, 19, 17>>(19, 17)));
    CALL_SUBTEST((madd_test<Array<bfloat16, 19, 17>>(19, 17)));
    CALL_SUBTEST((madd_test<Array<long double, 5, 5>>(5, 5)));
    CALL_SUBTEST((madd_test<ArrayXXi>(19, 17)));
    CALL_SUBTEST((madd_test<Array<uint32_t, Dynamic, Dynamic>>(19, 17)));
    CALL_SUBTEST((madd_test<ArrayXXcf>(19, 17)));
    CALL_SUBTEST((madd_test<ArrayXXcd>(5, 5)));
    CALL_SUBTEST(madd_layouts_test());
    CALL_SUBTEST((widening_madd_test<half, float>(19, 17)));
    CALL_SUBTEST((widening_madd_test<bfloat16, float>(19, 17)));
    CALL_SUBTEST((widening_madd_test<float, double>(19, 17)));
    CALL_SUBTEST((widening_madd_test<std::complex<float>, std::complex<double>>(5, 5)));
  }
  CALL_SUBTEST((widening_madd_deterministic_test<half, float>()));
  CALL_SUBTEST((widening_madd_deterministic_test<bfloat16, float>()));
  CALL_SUBTEST((widening_madd_deterministic_test<float, double>()));
}
