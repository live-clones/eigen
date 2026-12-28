// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"
#include "fp_control.h"

#if defined(EIGEN_VECTORIZE_AVX2) && defined(EIGEN_VECTORIZE_FMA)
static void packetmath_cbrt_avx2_midpoints() {
  using namespace Eigen;
  using internal::Packet4d;
  // All three exponent remainders. The expected values were checked by exactly cubing the adjacent midpoints.
  const double x[] = {0.50099716660068738, -1.0008163376817305, 2.0051267258752654, -0.502038251003318};
  const double expected[] = {0.79422781004956, -1.0002720385488939, 1.2609966763186524, -0.7947775710440278};
  double out[4];
  internal::pstoreu(out, internal::pcbrt(internal::ploadu<Packet4d>(x)));
  for (int lane = 0; lane < 4; ++lane) {
    VERIFY_IS_EQUAL(out[lane], expected[lane]);
  }

  ScopedFlushToZero gradual(FlushToZeroMode::None);
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = numext::bit_cast<double>(uint64_t(0x7ff8000000001234ull));
  const double special[] = {-0.0, -inf, nan, -(std::numeric_limits<double>::denorm_min)()};
  const double special_expected[] = {-0.0, -inf, nan, -std::ldexp(1.0, -358)};
  for (int lane = 0; lane < 4; ++lane) {
    if (lane == 3 && !gradual.isSupported()) continue;
    double in[4] = {x[0], x[1], x[2], x[3]};
    in[lane] = special[lane];
    internal::pstoreu(out, internal::pcbrt(internal::ploadu<Packet4d>(in)));
    for (int i = 0; i < 4; ++i) {
      const double ref = i == lane ? special_expected[lane] : expected[i];
      VERIFY_IS_EQUAL(numext::bit_cast<uint64_t>(out[i]), numext::bit_cast<uint64_t>(ref));
    }
  }
}

static void packetmath_cbrt_avx2_subnormal() {
  using namespace Eigen;
  using internal::Packet4d;
  const uint64_t bits[] = {0x0000000000000001ull, 0x8000000000000008ull, 0x0008000000000000ull, 0x8000000000000000ull};
  const double expected[] = {std::ldexp(1.0, -358), -std::ldexp(1.0, -357), std::ldexp(1.0, -341), -0.0};
  for (const auto mode : {FlushToZeroMode::None, FlushToZeroMode::Both}) {
    ScopedFlushToZero flush(mode);
    if (!flush.isSupported()) continue;
    for (int start = 0; start < 4; ++start) {
      double input[4], output[4];
      for (int lane = 0; lane < 4; ++lane) input[lane] = numext::bit_cast<double>(bits[(start + lane) % 4]);
      internal::pstoreu(output, internal::pcbrt(internal::ploadu<Packet4d>(input)));
      for (int lane = 0; lane < 4; ++lane) {
        VERIFY_IS_EQUAL(numext::bit_cast<uint64_t>(output[lane]),
                        numext::bit_cast<uint64_t>(expected[(start + lane) % 4]));
      }
    }
  }
}
#endif

// Out of line, so that the compiler cannot move the arithmetic across the mode changes of ScopedFlushToZero.
template <typename Values>
EIGEN_DONT_INLINE void eval_packet_roots(const Values& x, Values& root, Values& reciprocal_root) {
  root = x.cbrt();
  reciprocal_root = x.rcbrt();
}

// The cube roots of a subnormal are normal, and accurate also where the hardware treats subnormal operands as zero.
template <typename Scalar>
void packet_roots_of_subnormals() {
  using PacketTraits = internal::packet_traits<Scalar>;
  EIGEN_IF_CONSTEXPR (!PacketTraits::HasCbrt || !PacketTraits::HasRcbrt) return;
  using Bits = typename numext::get_integer_by_size<sizeof(Scalar)>::unsigned_type;
  // The smallest subnormal is 2^(1 - 3 * 50) for float and 2^(-3 * 358) for double.
  constexpr bool kIsFloat = std::is_same<Scalar, float>::value;
  const double unit_root = kIsFloat ? std::ldexp(std::cbrt(2.0), -50) : std::ldexp(1.0, -358);
  // Leaves room for std::cbrt in the reference.
  const double tolerance = 8 * static_cast<double>(NumTraits<Scalar>::epsilon());
  const Bits multiples[] = {1, 8, 5, static_cast<Bits>(Bits(1) << (NumTraits<Scalar>::digits() - 2))};
  Eigen::Array<Scalar, 64, 1> x, root, reciprocal_root;
  for (int i = 0; i < x.size(); ++i) x[i] = numext::bit_cast<Scalar>(multiples[i % 4]);
  forEachFlushToZeroMode([&](FlushToZeroMode) {
    eval_packet_roots(x, root, reciprocal_root);
    ScopedFlushToZero gradual(FlushToZeroMode::None);
    for (int i = 0; i < x.size(); ++i) {
      const double expected = unit_root * std::cbrt(static_cast<double>(multiples[i % 4]));
      VERIFY(std::abs(static_cast<double>(root[i]) / expected - 1.0) <= tolerance);
      VERIFY(std::abs(static_cast<double>(reciprocal_root[i]) * expected - 1.0) <= tolerance);
    }
  });
}

// The cube roots of finite nonzero values raise no exception other than FE_INEXACT.
template <typename Scalar>
void packet_roots_raise_no_exceptions() {
  using PacketTraits = internal::packet_traits<Scalar>;
  EIGEN_IF_CONSTEXPR (!PacketTraits::HasCbrt || !PacketTraits::HasRcbrt) return;
  static constexpr int kSize = 64;
  using Values = Eigen::Array<Scalar, kSize, 1>;
  constexpr int kFlags = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW;
  const Scalar min = (std::numeric_limits<Scalar>::min)(), max = (std::numeric_limits<Scalar>::max)();
  const auto evaluate = [](const Scalar* in, Scalar* out) {
    const Eigen::Map<const Values> values(in);
    Eigen::Map<Values> root(out), reciprocal_root(out + kSize);
    root = values.cbrt();
    reciprocal_root = values.rcbrt();
  };
  for (const Scalar& value : {Scalar(2.5), Scalar(-5), Scalar(0.3), Scalar(1), min, max}) {
    const Values x = Values::Constant(value);
    Eigen::Array<Scalar, 2 * kSize, 1> roots;
    const int raised = fp_exceptions_raised_by_staged<kSize, 2 * kSize>(kFlags, x.data(), roots.data(), evaluate);
    if (raised < 0) return;
    VERIFY_IS_EQUAL(raised, 0);
    VERIFY_IS_APPROX((roots.template head<kSize>() * roots.template tail<kSize>()).eval(), Values::Ones());
  }
}

// The coefficients that do not fill a packet, and those of an expression that is not vectorized, get the result that a
// packet gives.
template <typename Scalar, typename Root>
void root_is_independent_of_position(Scalar value, const Root& root) {
  using Values = Eigen::Array<Scalar, Eigen::Dynamic, 1>;
  const Values packet = root(Values::Constant(internal::packet_traits<Scalar>::size, value).eval());
  const auto verify_root = [&](const auto& x) {
    const auto actual = root(x).eval();
    VERIFY_IS_CWISE_EQUAL(actual, Values::Constant(actual.size(), packet[0]).eval());
  };
  verify_root(Eigen::Array<Scalar, 1, 1>::Constant(value).eval());
  verify_root(Eigen::Array<Scalar, 7, 1>::Constant(value).eval());
  verify_root(Eigen::Array<Scalar, 37, 1>::Constant(value).eval());
  const Values values = Values::Constant(2 * 37, value);
  for (Index size = 1; size <= 37; ++size) {
    verify_root(values.head(size));
    verify_root(values(Eigen::seqN(0, size, 2)));
  }
}

template <typename Scalar>
void roots_are_independent_of_position() {
  const auto cbrt = [](const auto& x) { return x.cbrt(); };
  const auto rcbrt = [](const auto& x) { return x.rcbrt(); };
  // For each fixed value, the root from std::cbrt of glibc 2.43 differs from that of a packet in one of the types. The
  // inputs of cbrt are not random: with AVX2 and FMA, the kernels for 2 and 4 doubles differ in the last bit for about
  // 1 input in 10^6.
  for (double value : {0.283418804, 0.37720799374672398}) {
    root_is_independent_of_position(static_cast<Scalar>(value), cbrt);
  }
  for (double value : {0.125731722, 0.13242623984184224, internal::random<double>(0.125, 1.0)}) {
    root_is_independent_of_position(static_cast<Scalar>(value), rcbrt);
  }
}

EIGEN_DECLARE_TEST(packet_cbrt) {
  const Eigen::Array<double, 4, 1> cubes(8.0, -27.0, 64.0, -125.0);
  const Eigen::Array<double, 4, 1> roots(2.0, -3.0, 4.0, -5.0);
  VERIFY_IS_APPROX(cubes.cbrt().eval(), roots);
  packet_roots_of_subnormals<float>();
  packet_roots_of_subnormals<double>();
  packet_roots_raise_no_exceptions<float>();
  packet_roots_raise_no_exceptions<double>();
  roots_are_independent_of_position<float>();
  roots_are_independent_of_position<double>();
  roots_are_independent_of_position<Eigen::half>();
  roots_are_independent_of_position<Eigen::bfloat16>();
#if defined(EIGEN_VECTORIZE_AVX2) && defined(EIGEN_VECTORIZE_FMA)
  packetmath_cbrt_avx2_midpoints();
  packetmath_cbrt_avx2_subnormal();
#endif
}
