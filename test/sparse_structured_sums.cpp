// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Sparse matrices assigned from and summed with diagonal, permutation and scaled permutation matrices, and assigned
// from dense triangular views.

#include "sparse.h"
#include "sparse_test_helpers.h"

// Position + Displacement, Displacement + Position and Position - Displacement are positions. The sum of two positions,
// Displacement - Position and the products have no trait, and a displacement does not convert to a position.
template <int Kind>
struct AffineScalar {
  AffineScalar() = default;
  AffineScalar(double v) : value(v) {}
  double value = 0;
};
using Position = AffineScalar<0>;
using Displacement = AffineScalar<1>;
Position operator+(const Position& a, const Displacement& b) { return a.value + b.value; }
Position operator+(const Displacement& a, const Position& b) { return a.value + b.value; }
Position operator-(const Position& a, const Displacement& b) { return a.value - b.value; }

namespace Eigen {
template <>
struct ScalarBinaryOpTraits<Position, Displacement, internal::scalar_sum_op<Position, Displacement>> {
  using ReturnType = Position;
};
template <>
struct ScalarBinaryOpTraits<Displacement, Position, internal::scalar_sum_op<Displacement, Position>> {
  using ReturnType = Position;
};
template <>
struct ScalarBinaryOpTraits<Position, Displacement, internal::scalar_difference_op<Position, Displacement>> {
  using ReturnType = Position;
};
template <>
struct ScalarBinaryOpTraits<Position, Displacement, internal::add_assign_op<Position, Displacement>> {
  using ReturnType = Position;
};
template <>
struct ScalarBinaryOpTraits<Position, Displacement, internal::sub_assign_op<Position, Displacement>> {
  using ReturnType = Position;
};
}  // namespace Eigen

template <typename Lhs, typename Rhs, typename = void>
struct has_sum : std::false_type {};
template <typename Lhs, typename Rhs>
struct has_sum<Lhs, Rhs, internal::void_t<decltype(std::declval<Lhs>() + std::declval<Rhs>())>> : std::true_type {};
template <typename Lhs, typename Rhs, typename = void>
struct has_difference : std::false_type {};
template <typename Lhs, typename Rhs>
struct has_difference<Lhs, Rhs, internal::void_t<decltype(std::declval<Lhs>() - std::declval<Rhs>())>>
    : std::true_type {};

template <typename SparseType>
Matrix<bool, Dynamic, Dynamic> stored_pattern(const SparseType& sparse) {
  Matrix<bool, Dynamic, Dynamic> pattern =
      Matrix<bool, Dynamic, Dynamic>::Constant(sparse.rows(), sparse.cols(), false);
  for (Index outer = 0; outer < sparse.outerSize(); ++outer)
    for (typename SparseType::InnerIterator it(sparse, outer); it; ++it) pattern(it.row(), it.col()) = true;
  return pattern;
}

// The sums under test perform one addition per coefficient, on the operands the dense reference adds, so the
// comparison is exact. `pattern` is the union of the operands' stored coefficients.
template <typename SparseType, typename DenseType>
void check_sparse(const SparseType& result, const DenseType& reference, const Matrix<bool, Dynamic, Dynamic>& pattern,
                  bool expectCompressed = true) {
  VERIFY_IS_EQUAL(result.rows(), reference.rows());
  VERIFY_IS_EQUAL(result.cols(), reference.cols());
  if (expectCompressed) VERIFY(result.isCompressed());
  VERIFY_IS_EQUAL(result.innerIndicesAreSorted(), result.outerSize());
  VERIFY_IS_EQUAL(result.nonZeros(), pattern.count());
  VERIFY(stored_pattern(result) == pattern);
  VERIFY_IS_EQUAL(DenseType(result), reference);
}

// Every operation that combines the sparse matrix `sparse` with the structured matrix `structured`. `refStructured`
// and `structuredPattern` are its dense value and its stored coefficients.
template <typename SparseType, typename Structured, typename DenseType>
void check_structured(const SparseType& sparse, const DenseType& refSparse, const Structured& structured,
                      const DenseType& refStructured, const Matrix<bool, Dynamic, Dynamic>& structuredPattern) {
  using Scalar = typename DenseType::Scalar;
  using ResultType =
      SparseMatrix<Scalar, SparseType::IsRowMajor ? RowMajor : ColMajor, typename SparseType::StorageIndex>;
  using TransposedResultType =
      SparseMatrix<Scalar, SparseType::IsRowMajor ? ColMajor : RowMajor, typename SparseType::StorageIndex>;
  using Pattern = Matrix<bool, Dynamic, Dynamic>;
  const Index n = refSparse.rows();
  const Pattern sparsePattern = stored_pattern(sparse);
  const Pattern sumPattern = sparsePattern || structuredPattern;

  STATIC_CHECK((std::is_same<decltype(sparse + structured), ResultType>::value));
  STATIC_CHECK((std::is_same<decltype(structured + sparse), ResultType>::value));
  STATIC_CHECK((std::is_same<decltype(sparse - structured), ResultType>::value));
  STATIC_CHECK((std::is_same<decltype(structured - sparse), ResultType>::value));
  STATIC_CHECK((std::is_same<decltype(sparse.transpose() + structured), TransposedResultType>::value));

  check_sparse(sparse + structured, DenseType(refSparse + refStructured), sumPattern);
  check_sparse(structured + sparse, DenseType(refStructured + refSparse), sumPattern);
  check_sparse(sparse - structured, DenseType(refSparse - refStructured), sumPattern);
  check_sparse(structured - sparse, DenseType(refStructured - refSparse), sumPattern);

  // Sparse expression operands, including one of the other storage order.
  check_sparse(sparse.transpose() + structured, DenseType(refSparse.transpose() + refStructured),
               Pattern(sparsePattern.transpose() || structuredPattern));
  check_sparse(structured - sparse.transpose(), DenseType(refStructured - refSparse.transpose()),
               Pattern(sparsePattern.transpose() || structuredPattern));
  check_sparse(-sparse + structured, DenseType(-refSparse + refStructured), sumPattern);
  check_sparse((sparse + sparse) - structured, DenseType((refSparse + refSparse) - refStructured), sumPattern);

  // Aliasing: the operators return an evaluated matrix.
  ResultType aliased = sparse.template cast<Scalar>();
  aliased = aliased + structured;
  check_sparse(aliased, DenseType(refSparse + refStructured), sumPattern);
  aliased = structured - aliased;
  check_sparse(aliased, DenseType(refStructured - (refSparse + refStructured)), sumPattern);

  // Construction and assignment, into empty, differently sized, nonempty and uncompressed destinations.
  check_sparse(ResultType(structured), refStructured, structuredPattern);
  ResultType assigned;
  assigned = structured;
  check_sparse(assigned, refStructured, structuredPattern);
  assigned.resize(n + 2, n + 3);
  assigned = structured;
  check_sparse(assigned, refStructured, structuredPattern);
  assigned = sparse.template cast<Scalar>();
  assigned = structured;
  check_sparse(assigned, refStructured, structuredPattern);
  assigned = sparse.template cast<Scalar>();
  assigned.uncompress();
  assigned = structured;
  check_sparse(assigned, refStructured, structuredPattern);

  // Compound assignment, into compressed, uncompressed and empty destinations. The in-place diagonal kernel
  // keeps the destination's storage mode.
  for (int uncompress = 0; uncompress < 2; ++uncompress) {
    ResultType compound = sparse.template cast<Scalar>();
    if (uncompress)
      compound.uncompress();
    else
      compound.makeCompressed();
    compound += structured;
    check_sparse(compound, DenseType(refSparse + refStructured), sumPattern, false);
    compound -= structured;
    check_sparse(compound, DenseType((refSparse + refStructured) - refStructured), sumPattern, false);
    compound = sparse.template cast<Scalar>();
    if (uncompress) compound.uncompress();
    compound -= structured;
    check_sparse(compound, DenseType(refSparse - refStructured), sumPattern, false);
  }
  ResultType empty(n, n);
  empty += structured;
  check_sparse(empty, refStructured, structuredPattern, false);
  empty.setZero();
  empty -= structured;
  check_sparse(empty, DenseType(-refStructured), structuredPattern, false);
}

template <typename PermutationType>
void set_random_permutation(PermutationType& permutation, Index n) {
  permutation.setIdentity(n);
  for (Index i = 0; i < n; ++i) permutation.applyTranspositionOnTheRight(i, internal::random<Index>(i, n - 1));
}

template <typename Scalar>
Matrix<Scalar, Dynamic, 1> random_nonzero_vector(Index n) {
  Matrix<Scalar, Dynamic, 1> v = Matrix<Scalar, Dynamic, 1>::Random(n);
  for (Index i = 0; i < n; ++i)
    if (numext::is_exactly_zero(v(i))) v(i) = Scalar(1);
  return v;
}

// A random sparse matrix with an empty inner vector, a missing diagonal coefficient and a stored coefficient where
// `permutation` has a one, together with its dense value. initSparse leaves the matrix uncompressed.
template <typename SparseType, typename DenseType, typename PermutationType>
void init_operand(SparseType& sparse, DenseType& reference, const PermutationType& permutation) {
  using Scalar = typename SparseType::Scalar;
  const Index n = reference.rows();
  reference.setZero();
  sparse.resize(n, n);
  initSparse<Scalar>(0.3, reference, sparse);
  if (n < 3) return;
  const Index emptied = internal::random<Index>(0, n - 1);
  const Index noDiagonal = (emptied + 1) % n;
  Index shared = (emptied + 2) % n;
  // The stored coefficient must not be the one removed from the diagonal or lie in the emptied row or column.
  for (Index tries = 0; tries < n; ++tries, shared = (shared + 1) % n) {
    const Index row = internal::convert_index<Index>(permutation.indices()(shared));
    if (shared != emptied && row != emptied && !(row == noDiagonal && shared == noDiagonal)) break;
  }
  sparse.prune([&](Index row, Index col, const Scalar&) {
    return row != emptied && col != emptied && !(row == noDiagonal && col == noDiagonal);
  });
  reference.row(emptied).setZero();
  reference.col(emptied).setZero();
  reference(noDiagonal, noDiagonal) = Scalar(0);
  const Index sharedRow = internal::convert_index<Index>(permutation.indices()(shared));
  if (shared != emptied && sharedRow != emptied && !(sharedRow == noDiagonal && shared == noDiagonal)) {
    sparse.coeffRef(sharedRow, shared) = Scalar(3);
    reference(sharedRow, shared) = Scalar(3);
  }
}

template <typename DenseType, typename Indices>
DenseType dense_permutation(const Indices& indices) {
  const Index n = indices.size();
  DenseType dense = DenseType::Zero(n, n);
  for (Index k = 0; k < n; ++k) dense(Index(indices(k)), k) = typename DenseType::Scalar(1);
  return dense;
}

// SparseScalar and StructuredScalar differ in the mixed real/complex cases; the results take the promoted type.
template <typename SparseScalar, typename StructuredScalar, int Options, typename StorageIndex,
          typename PermutationIndex>
void sparse_structured_sums(Index n) {
  using Scalar = typename ScalarBinaryOpTraits<SparseScalar, StructuredScalar>::ReturnType;
  using SparseType = SparseMatrix<SparseScalar, Options, StorageIndex>;
  using DenseType = Matrix<Scalar, Dynamic, Dynamic>;
  using OperandDenseType = Matrix<SparseScalar, Dynamic, Dynamic>;
  using Pattern = Matrix<bool, Dynamic, Dynamic>;
  using PermutationType = PermutationMatrix<Dynamic, Dynamic, PermutationIndex>;

  PermutationType permutation;
  set_random_permutation(permutation, n);
  const OperandDenseType refOperandPermutation = dense_permutation<OperandDenseType>(permutation.indices());
  const Pattern permutationPattern = (refOperandPermutation.array() != SparseScalar(0)).matrix();
  const Pattern diagonalPattern = Pattern::Identity(n, n);

  OperandDenseType refOperand(n, n);
  SparseType uncompressed(n, n);
  init_operand(uncompressed, refOperand, permutation);
  SparseType compressed = uncompressed;
  compressed.makeCompressed();
  VERIFY(compressed.isCompressed());
  if (n >= 3) VERIFY(!uncompressed.isCompressed());
  const DenseType refSparse = refOperand.template cast<Scalar>();

  const Matrix<StructuredScalar, Dynamic, 1> diagonal = random_nonzero_vector<StructuredScalar>(n);
  const DenseType refDiagonal = DenseType(diagonal.template cast<Scalar>().asDiagonal());
  const DiagonalMatrix<StructuredScalar, Dynamic> diagonalMatrix(diagonal);
  const Matrix<StructuredScalar, Dynamic, 1> scales = random_nonzero_vector<StructuredScalar>(n);
  const ScaledPermutationMatrix<StructuredScalar, Dynamic, Dynamic, PermutationIndex> scaled(permutation.indices(),
                                                                                             scales);
  DenseType refScaled = DenseType::Zero(n, n);
  for (Index k = 0; k < n; ++k) refScaled(Index(permutation.indices()(k)), k) = Scalar(scales(k));

  for (const SparseType* sparse : {&compressed, &uncompressed}) {
    check_structured(*sparse, refSparse, diagonalMatrix, refDiagonal, diagonalPattern);
    check_structured(*sparse, refSparse, diagonal.asDiagonal(), refDiagonal, diagonalPattern);
    check_structured(*sparse, refSparse, scaled, refScaled, permutationPattern);
    // A permutation has no scalar type: the result has the sparse operand's.
    check_structured(*sparse, refOperand, permutation, refOperandPermutation, permutationPattern);
    check_structured(*sparse, refOperand, permutation.inverse(), OperandDenseType(refOperandPermutation.transpose()),
                     Pattern(permutationPattern.transpose()));
    check_structured(*sparse, refOperand, Inverse<const PermutationType>(permutation),
                     OperandDenseType(refOperandPermutation.transpose()), Pattern(permutationPattern.transpose()));
    check_structured(*sparse, refOperand, permutation.indices().asPermutation(), refOperandPermutation,
                     permutationPattern);
    const Map<PermutationType> mapped(permutation.indices().data(), n);
    check_structured(*sparse, refOperand, mapped, refOperandPermutation, permutationPattern);
  }
}

template <typename Scalar, int Options>
void sparse_structured_sums_fixed_size() {
  constexpr int kSize = 6;
  using SparseType = SparseMatrix<Scalar, Options>;
  using DenseType = Matrix<Scalar, Dynamic, Dynamic>;
  using Pattern = Matrix<bool, Dynamic, Dynamic>;

  PermutationMatrix<kSize> permutation;
  set_random_permutation(permutation, kSize);
  const DenseType refPermutation = dense_permutation<DenseType>(permutation.indices());
  const Pattern permutationPattern = (refPermutation.array() != Scalar(0)).matrix();

  DenseType refSparse(kSize, kSize);
  SparseType sparse(kSize, kSize);
  init_operand(sparse, refSparse, permutation);

  const Matrix<Scalar, kSize, 1> diagonal = random_nonzero_vector<Scalar>(kSize);
  const DiagonalMatrix<Scalar, kSize> diagonalMatrix(diagonal);
  const ScaledPermutationMatrix<Scalar, kSize> scaled(permutation, diagonalMatrix);
  DenseType refScaled = DenseType::Zero(kSize, kSize);
  for (Index k = 0; k < kSize; ++k) refScaled(permutation.indices()(k), k) = diagonal(k);

  check_structured(sparse, refSparse, diagonalMatrix, DenseType(diagonal.asDiagonal()),
                   Pattern::Identity(kSize, kSize));
  check_structured(sparse, refSparse, permutation, refPermutation, permutationPattern);
  check_structured(sparse, refSparse, permutation.transpose(), DenseType(refPermutation.transpose()),
                   Pattern(permutationPattern.transpose()));
  check_structured(sparse, refSparse, scaled, refScaled, permutationPattern);
  check_structured(sparse, refSparse, scaled.transpose(), DenseType(refScaled.transpose()),
                   Pattern(permutationPattern.transpose()));
}

// The result scalar comes from the trait of the sum or difference, not of the product, with the operands in order.
template <int Options>
void sparse_structured_sums_without_product() {
  const auto check = [](const SparseMatrix<Position, Options>& result, double at00, double at10, double at11) {
    VERIFY_IS_EQUAL(result.nonZeros(), 3);
    VERIFY_IS_EQUAL(result.coeff(0, 0).value, at00);
    VERIFY_IS_EQUAL(result.coeff(1, 0).value, at10);
    VERIFY_IS_EQUAL(result.coeff(1, 1).value, at11);
  };
  SparseMatrix<Position, Options> positions(2, 2);
  positions.insert(0, 0) = 1.0;
  positions.insert(1, 0) = 2.0;
  SparseMatrix<Displacement, Options> displacements(2, 2);
  displacements.insert(0, 0) = 1.0;
  displacements.insert(1, 0) = 2.0;
  const DiagonalMatrix<Position, 2> diagonalPositions(8.0, 16.0);
  const DiagonalMatrix<Displacement, 2> diagonalDisplacements(8.0, 16.0);

  check(positions + diagonalDisplacements, 9.0, 2.0, 16.0);
  check(diagonalDisplacements + positions, 9.0, 2.0, 16.0);
  check(displacements + diagonalPositions, 9.0, 2.0, 16.0);
  check(diagonalPositions + displacements, 9.0, 2.0, 16.0);
  check(positions - diagonalDisplacements, -7.0, 2.0, -16.0);
  check(diagonalPositions - displacements, 7.0, -2.0, 16.0);

  // Columns 0 and 1 of the swap have their coefficient in rows 1 and 0.
  const auto checkSwap = [](const SparseMatrix<Position, Options>& result, double at00, double at10, double at01) {
    VERIFY_IS_EQUAL(result.nonZeros(), 3);
    VERIFY_IS_EQUAL(result.coeff(0, 0).value, at00);
    VERIFY_IS_EQUAL(result.coeff(1, 0).value, at10);
    VERIFY_IS_EQUAL(result.coeff(0, 1).value, at01);
  };
  const ScaledPermutationMatrix<Position, 2> scaledPositions(Vector2i(1, 0), diagonalPositions.diagonal());
  const ScaledPermutationMatrix<Displacement, 2> scaledDisplacements(Vector2i(1, 0), diagonalDisplacements.diagonal());
  checkSwap(positions + scaledDisplacements, 1.0, 10.0, 16.0);
  checkSwap(scaledDisplacements + positions, 1.0, 10.0, 16.0);
  checkSwap(scaledPositions + displacements, 1.0, 10.0, 16.0);
  checkSwap(positions - scaledDisplacements, 1.0, -6.0, -16.0);
  checkSwap(scaledPositions - displacements, -1.0, 6.0, 16.0);
  SparseMatrix<Position, Options> compound = positions;
  compound += scaledDisplacements;
  checkSwap(compound, 1.0, 10.0, 16.0);
  compound = positions;
  compound -= scaledDisplacements;
  checkSwap(compound, 1.0, -6.0, -16.0);

  // Without a trait there is no operator, rather than one that does not compile.
  using PositionMatrix = SparseMatrix<Position, Options>;
  using DisplacementMatrix = SparseMatrix<Displacement, Options>;
  STATIC_CHECK((has_sum<PositionMatrix, DiagonalMatrix<Displacement, 2>>::value));
  STATIC_CHECK((has_sum<ScaledPermutationMatrix<Displacement, 2>, PositionMatrix>::value));
  STATIC_CHECK((has_difference<PositionMatrix, ScaledPermutationMatrix<Displacement, 2>>::value));
  STATIC_CHECK((!has_difference<DisplacementMatrix, DiagonalMatrix<Position, 2>>::value));
  STATIC_CHECK((!has_difference<ScaledPermutationMatrix<Displacement, 2>, PositionMatrix>::value));
  STATIC_CHECK((!has_sum<SparseMatrix<double, Options>, DiagonalMatrix<float, 2>>::value));
  STATIC_CHECK((!has_sum<ScaledPermutationMatrix<float, 2>, SparseMatrix<double, Options>>::value));
}

// A zero on the diagonal or among the scales is a stored coefficient of the result.
template <int Options>
void sparse_structured_sums_stored_zeros() {
  using Pattern = Matrix<bool, Dynamic, Dynamic>;
  SparseMatrix<double, Options> sparse(3, 3);
  sparse.insert(2, 0) = 5.0;
  const MatrixXd refSparse(sparse);
  const Vector3d values(1.0, 0.0, 2.0);
  const PermutationMatrix<3> permutation(Vector3i(1, 2, 0));
  const DiagonalMatrix<double, 3> diagonal(values);
  const ScaledPermutationMatrix<double, 3> scaled(permutation.indices(), values);
  check_structured(sparse, refSparse, diagonal, MatrixXd(values.asDiagonal()), Pattern(Pattern::Identity(3, 3)));
  check_structured(sparse, refSparse, scaled, MatrixXd(permutation * MatrixXd(values.asDiagonal())),
                   Pattern(dense_permutation<MatrixXd>(permutation.indices()).array() != 0.0));
}

#ifdef EIGEN_EXCEPTIONS
// An 8-bit StorageIndex holds at most 127 entries. A structured operand with more, or a sum whose merged pattern has
// more, throws and leaves the destination as it was.
template <int Options>
void sparse_structured_sums_index_overflow() {
  using SparseType = SparseMatrix<double, Options, signed char>;
  const auto check = [](const SparseType& initial, const auto& structured) {
    SparseType dst = initial;
    if (structured.rows() > 127) {
      verify_bad_alloc_keeps(dst, [&] { dst = structured; });
    } else {
      VERIFY(!throws_bad_alloc([&] { dst = structured; }));
      VERIFY_IS_EQUAL(dst.nonZeros(), structured.rows());
      dst = initial;
    }
    verify_bad_alloc_keeps(dst, [&] { dst += structured; });
    verify_bad_alloc_keeps(dst, [&] { dst -= structured; });
    verify_bad_alloc_keeps(dst, [&] { dst = dst + structured; });
    verify_bad_alloc_keeps(dst, [&] { dst = structured - dst; });
  };

  // 127 entries fit, in an empty destination too, and 128 do not.
  for (const Index n : {Index(127), Index(128)}) {
    PermutationMatrix<Dynamic> identity(n);
    identity.setIdentity();
    const VectorXd ones = VectorXd::Ones(n);
    const auto checkLimit = [n](const auto& structured) {
      SparseType dst(n, n);
      const auto run = [&](const auto& operation) {
        dst.setZero();
        VERIFY_IS_EQUAL(throws_bad_alloc(operation), n > 127);
        VERIFY_IS_EQUAL(dst.nonZeros(), n > 127 ? 0 : n);
      };
      run([&] { dst = structured; });
      run([&] { dst += structured; });
      run([&] { dst -= structured; });
      run([&] { dst = dst + structured; });
      run([&] { dst = structured - dst; });
    };
    checkLimit(ones.asDiagonal());
    checkLimit(identity);
    checkLimit(ScaledPermutationMatrix<double, Dynamic>(identity.indices(), ones));
  }

  for (const Index n : {Index(100), Index(200)}) {
    // Neither the cyclic shift by one nor its inverse shares a coefficient with `sparse`: 100 + 60 > 127.
    PermutationMatrix<Dynamic> shift(n);
    std::vector<Triplet<double>> triplets;
    for (Index k = 0; k < n; ++k) shift.indices()(k) = static_cast<int>((k + 1) % n);
    for (Index k = 0; k < 60; ++k) triplets.emplace_back(static_cast<int>(k + 2), static_cast<int>(k), 1.0 + double(k));
    SparseType sparse(n, n);
    sparse.setFromTriplets(triplets.begin(), triplets.end());
    const VectorXd scales = VectorXd::LinSpaced(n, 1.0, 2.0);
    check(sparse, shift);
    check(sparse, shift.inverse());
    check(sparse, ScaledPermutationMatrix<double, Dynamic>(shift.indices(), scales));
  }
}
#endif

// `view` is a triangular view of a dense expression with the coefficients `nested`. Every coefficient of the triangle
// is stored, zeros included, except the zero diagonal of the strict modes.
template <int Options, typename StorageIndex, typename Scalar, unsigned int Mode, typename View, typename NestedDense>
void check_triangular_view(const View& view, const NestedDense& nested) {
  using SparseType = SparseMatrix<Scalar, Options, StorageIndex>;
  using DenseType = Matrix<Scalar, Dynamic, Dynamic>;
  using Pattern = Matrix<bool, Dynamic, Dynamic>;
  const Index rows = nested.rows();
  const Index cols = nested.cols();

  DenseType reference = DenseType::Zero(rows, cols);
  Pattern pattern = Pattern::Constant(rows, cols, false);
  for (Index j = 0; j < cols; ++j) {
    for (Index i = 0; i < rows; ++i) {
      const bool inTriangle = i == j ? (Mode & ZeroDiag) == 0 : ((Mode & Upper) != 0) == (i < j);
      if (!inTriangle) continue;
      pattern(i, j) = true;
      reference(i, j) = i == j && (Mode & UnitDiag) != 0 ? Scalar(1) : Scalar(nested(i, j));
    }
  }

  check_sparse(SparseType(view), reference, pattern);
  SparseType assigned;
  assigned = view;
  check_sparse(assigned, reference, pattern);

  DenseType refSparse = DenseType::Zero(rows, cols);
  SparseType sparse(rows, cols);
  if (rows > 0 && cols > 0) initSparse<Scalar>(0.3, refSparse, sparse);
  const Pattern sumPattern = stored_pattern(sparse) || pattern;
  for (int uncompress = 0; uncompress < 2; ++uncompress) {
    SparseType initial = sparse;
    if (uncompress)
      initial.uncompress();
    else
      initial.makeCompressed();
    SparseType dst = initial;
    dst = view;
    check_sparse(dst, reference, pattern);
    dst = initial;
    dst += view;
    check_sparse(dst, DenseType(refSparse + reference), sumPattern, false);
    dst = initial;
    dst -= view;
    check_sparse(dst, DenseType(refSparse - reference), sumPattern, false);
  }
}

template <typename Scalar, typename SrcScalar, int Options, typename StorageIndex, int SrcOptions, unsigned int Mode>
void sparse_from_triangular_view(Index rows, Index cols) {
  using SrcType = Matrix<SrcScalar, Dynamic, Dynamic, SrcOptions>;
  SrcType dense = SrcType::Random(rows, cols);
  if (rows > 1 && cols > 1) {
    dense(0, 0) = dense(0, 1) = dense(1, 0) = SrcScalar(0);
  }
  check_triangular_view<Options, StorageIndex, Scalar, Mode>(dense.template triangularView<Mode>(), dense);
  // Expressions without direct access, and a strided block.
  const SrcType sum = dense.conjugate() + dense;
  check_triangular_view<Options, StorageIndex, Scalar, Mode>(
      (dense.conjugate() + dense).template triangularView<Mode>(), sum);
  const SrcType adjoint = dense.adjoint();
  check_triangular_view<Options, StorageIndex, Scalar, Mode>(dense.adjoint().template triangularView<Mode>(), adjoint);
  SrcType larger = SrcType::Random(rows + 2, cols + 3);
  larger.block(1, 2, rows, cols) = dense;
  check_triangular_view<Options, StorageIndex, Scalar, Mode>(
      larger.block(1, 2, rows, cols).template triangularView<Mode>(), dense);
}

template <typename Scalar, typename SrcScalar, int Options, typename StorageIndex, int SrcOptions>
void sparse_from_triangular_views() {
  const Index n = internal::random<Index>(3, 12);
  const Index sizes[][2] = {{0, 0}, {0, 3}, {3, 0}, {1, 1}, {1, 5}, {5, 1}, {n, n}, {n, n + 3}, {n + 3, n}};
  for (const auto& size : sizes) {
    sparse_from_triangular_view<Scalar, SrcScalar, Options, StorageIndex, SrcOptions, Upper>(size[0], size[1]);
    sparse_from_triangular_view<Scalar, SrcScalar, Options, StorageIndex, SrcOptions, Lower>(size[0], size[1]);
    sparse_from_triangular_view<Scalar, SrcScalar, Options, StorageIndex, SrcOptions, UnitUpper>(size[0], size[1]);
    sparse_from_triangular_view<Scalar, SrcScalar, Options, StorageIndex, SrcOptions, UnitLower>(size[0], size[1]);
    sparse_from_triangular_view<Scalar, SrcScalar, Options, StorageIndex, SrcOptions, StrictlyUpper>(size[0], size[1]);
    sparse_from_triangular_view<Scalar, SrcScalar, Options, StorageIndex, SrcOptions, StrictlyLower>(size[0], size[1]);
  }
}

// The view's expression reads the destination.
template <int Options>
void sparse_from_triangular_view_aliasing() {
  const Index n = 7;
  MatrixXd refSparse = MatrixXd::Zero(n, n);
  SparseMatrix<double, Options> initial(n, n);
  initSparse<double>(0.4, refSparse, initial);
  const MatrixXd dense = MatrixXd::Random(n, n);
  const MatrixXd product = refSparse * dense;
  const MatrixXd triangle = product.triangularView<Lower>();
  SparseMatrix<double, Options> dst = initial;
  dst = (dst * dense).template triangularView<Lower>();
  VERIFY_IS_APPROX(MatrixXd(dst), triangle);
  dst = initial;
  dst += (dst * dense).template triangularView<Lower>();
  VERIFY_IS_APPROX(MatrixXd(dst), MatrixXd(refSparse + triangle));
  dst = initial;
  dst -= (dst * dense).template triangularView<Lower>();
  VERIFY_IS_APPROX(MatrixXd(dst), MatrixXd(refSparse - triangle));
}

#ifdef EIGEN_EXCEPTIONS
// With an 8-bit StorageIndex, the 120 entries of a triangle of size 15 fit and the 136 of size 16 do not.
template <int Options>
void sparse_from_triangular_view_index_overflow() {
  using SparseType = SparseMatrix<double, Options, signed char>;
  for (const Index n : {Index(15), Index(16)}) {
    const MatrixXd dense = MatrixXd::Random(n, n);
    SparseType dst(n, n);
    dst.insert(1, 1) = 3.0;
    if (n == 15) {
      VERIFY(!throws_bad_alloc([&] { dst = dense.triangularView<Upper>(); }));
      VERIFY_IS_EQUAL(dst.nonZeros(), 120);
    } else {
      verify_bad_alloc_keeps(dst, [&] { dst = dense.triangularView<Upper>(); });
      verify_bad_alloc_keeps(dst, [&] { dst += dense.triangularView<Lower>(); });
      verify_bad_alloc_keeps(dst, [&] { dst -= dense.triangularView<Lower>(); });
    }
  }

  // Each of the two inner vectors has a size that Index can hold, but their sum overflows it.
  constexpr bool IsRowMajor = (Options & RowMajor) != 0;
  constexpr unsigned int Mode = IsRowMajor ? Upper : Lower;
  const Index highest = NumTraits<Index>::highest();
  const auto zero = MatrixXd::Zero(IsRowMajor ? 2 : highest, IsRowMajor ? highest : 2);
  SparseMatrix<double, Options, Index> dst(3, 3);
  dst.insert(1, 1) = 3.0;
  verify_bad_alloc_keeps(dst, [&] { dst = zero.template triangularView<Mode>(); });
}
#endif

void structured_shape_traits() {
  using internal::is_sparse_assignable_structured;
  STATIC_CHECK((is_sparse_assignable_structured<DiagonalMatrix<double, 3>>::value));
  STATIC_CHECK((is_sparse_assignable_structured<DiagonalWrapper<const VectorXd>>::value));
  STATIC_CHECK((is_sparse_assignable_structured<PermutationMatrix<Dynamic>>::value));
  STATIC_CHECK((is_sparse_assignable_structured<Inverse<PermutationMatrix<Dynamic>>>::value));
  STATIC_CHECK((is_sparse_assignable_structured<Inverse<const PermutationMatrix<Dynamic>>>::value));
  STATIC_CHECK((is_sparse_assignable_structured<PermutationWrapper<VectorXi>>::value));
  STATIC_CHECK((is_sparse_assignable_structured<ScaledPermutationMatrix<float, 4>>::value));
  // Dense and sparse expressions keep their own sums, and the other structured types have no sparse kernel.
  STATIC_CHECK((!is_sparse_assignable_structured<MatrixXd>::value));
  STATIC_CHECK((!is_sparse_assignable_structured<SparseMatrix<double>>::value));
  STATIC_CHECK((!is_sparse_assignable_structured<TriangularView<MatrixXd, Upper>>::value));
  STATIC_CHECK((!is_sparse_assignable_structured<SelfAdjointView<MatrixXd, Lower>>::value));
  STATIC_CHECK((!is_sparse_assignable_structured<SkewSymmetricMatrix3<double>>::value));
  // Sums of two sparse or of a sparse and a dense expression stay lazy.
  STATIC_CHECK((!std::is_same<decltype(std::declval<SparseMatrix<double>>() + std::declval<SparseMatrix<double>>()),
                              SparseMatrix<double>>::value));
  STATIC_CHECK(
      (!std::is_same<decltype(std::declval<SparseMatrix<double>>() + std::declval<MatrixXd>()), MatrixXd>::value));
}

EIGEN_DECLARE_TEST(sparse_structured_sums) {
  for (int i = 0; i < g_repeat + 3; i++) {
    // Sizes 0 to 2 have no room for the forced empty vector, missing diagonal and shared coefficient. They come on top
    // of g_repeat, which can be 1.
    const Index n = i < 3 ? Index(i) : internal::random<Index>(3, 40);
    EIGEN_UNUSED_VARIABLE(n);
    CALL_SUBTEST_1((sparse_structured_sums<double, double, ColMajor, int, int>(n)));
    CALL_SUBTEST_1((sparse_structured_sums<double, double, RowMajor, int, int>(n)));
    CALL_SUBTEST_2((sparse_structured_sums<std::complex<double>, std::complex<double>, ColMajor, short, int>(n)));
    CALL_SUBTEST_2(
        (sparse_structured_sums<std::complex<double>, std::complex<double>, RowMajor, std::ptrdiff_t, short>(n)));
    CALL_SUBTEST_3((sparse_structured_sums<float, float, RowMajor, short, std::ptrdiff_t>(n)));
    CALL_SUBTEST_3((sparse_structured_sums<float, float, ColMajor, std::ptrdiff_t, signed char>(n)));
    // Mixed real and complex operands.
    CALL_SUBTEST_4((sparse_structured_sums<std::complex<double>, double, ColMajor, int, int>(n)));
    CALL_SUBTEST_4((sparse_structured_sums<double, std::complex<double>, RowMajor, int, int>(n)));
    CALL_SUBTEST_5((sparse_structured_sums_fixed_size<double, ColMajor>()));
    CALL_SUBTEST_5((sparse_structured_sums_fixed_size<std::complex<double>, RowMajor>()));
    CALL_SUBTEST_6((sparse_from_triangular_views<double, double, ColMajor, int, ColMajor>()));
    CALL_SUBTEST_6((sparse_from_triangular_views<double, double, RowMajor, short, ColMajor>()));
    CALL_SUBTEST_7(
        (sparse_from_triangular_views<std::complex<float>, std::complex<float>, ColMajor, std::ptrdiff_t, RowMajor>()));
    CALL_SUBTEST_7((sparse_from_triangular_views<std::complex<double>, double, RowMajor, int, RowMajor>()));
    CALL_SUBTEST_6((sparse_from_triangular_view_aliasing<ColMajor>()));
    CALL_SUBTEST_6((sparse_from_triangular_view_aliasing<RowMajor>()));
  }
  CALL_SUBTEST_5((structured_shape_traits()));
  CALL_SUBTEST_5((sparse_structured_sums_without_product<ColMajor>()));
  CALL_SUBTEST_5((sparse_structured_sums_without_product<RowMajor>()));
  CALL_SUBTEST_5((sparse_structured_sums_stored_zeros<ColMajor>()));
  CALL_SUBTEST_5((sparse_structured_sums_stored_zeros<RowMajor>()));
#ifdef EIGEN_EXCEPTIONS
  CALL_SUBTEST_5((sparse_structured_sums_index_overflow<ColMajor>()));
  CALL_SUBTEST_5((sparse_structured_sums_index_overflow<RowMajor>()));
  CALL_SUBTEST_6((sparse_from_triangular_view_index_overflow<ColMajor>()));
  CALL_SUBTEST_6((sparse_from_triangular_view_index_overflow<RowMajor>()));
#endif
}
