// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2017 Gagan Goel <gagan.nith@gmail.com>
// Copyright (C) 2017 Benoit Steiner <benoit.steiner.goog@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TENSOR_TENSOR_TRACE_H
#define EIGEN_TENSOR_TENSOR_TRACE_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {
template <typename Dims, typename XprType>
struct traits<TensorTraceOp<Dims, XprType> > : public traits<XprType> {
  using Scalar = typename XprType::Scalar;
  using XprTraits = traits<XprType>;
  using StorageKind = typename XprTraits::StorageKind;
  using Index = typename XprTraits::Index;
  static constexpr int NumDimensions = XprTraits::NumDimensions - array_size<Dims>::value;
  static constexpr int Layout = XprTraits::Layout;
  enum {
    // Trace is read-only.
    Flags = traits<XprType>::Flags & ~LvalueBit
  };
};

template <typename Dims, typename XprType>
struct eval<TensorTraceOp<Dims, XprType>, Eigen::Dense> {
  using type = const TensorTraceOp<Dims, XprType>&;
};

}  // end namespace internal

/**
 * \ingroup Tensor_Module
 *
 * \brief Tensor Trace class.
 */
template <typename Dims, typename XprType>
class TensorTraceOp : public TensorBase<TensorTraceOp<Dims, XprType> > {
 public:
  using Scalar = typename Eigen::internal::traits<TensorTraceOp>::Scalar;
  using RealScalar = typename Eigen::NumTraits<Scalar>::Real;
  using CoeffReturnType = typename XprType::CoeffReturnType;
  using Nested = typename Eigen::internal::ref_selector<TensorTraceOp>::type;
  using StorageKind = typename Eigen::internal::traits<TensorTraceOp>::StorageKind;
  using Index = typename Eigen::internal::traits<TensorTraceOp>::Index;

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE TensorTraceOp(const XprType& expr, const Dims& dims)
      : m_xpr(expr), m_dims(dims) {}

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Dims& dims() const { return m_dims; }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const internal::remove_all_t<typename XprType::Nested>& expression() const {
    return m_xpr;
  }

 protected:
  typename XprType::Nested m_xpr;
  const Dims m_dims;
};

// Eval as rvalue
template <typename Dims, typename ArgType, typename Device>
struct TensorEvaluator<const TensorTraceOp<Dims, ArgType>, Device> {
  using XprType = TensorTraceOp<Dims, ArgType>;
  static constexpr int NumInputDims =
      internal::array_size<typename TensorEvaluator<ArgType, Device>::Dimensions>::value;
  static constexpr int NumReducedDims = internal::array_size<Dims>::value;
  static constexpr int NumOutputDims = NumInputDims - NumReducedDims;
  using Index = typename XprType::Index;
  using Dimensions = DSizes<Index, NumOutputDims>;
  using Scalar = typename XprType::Scalar;
  using CoeffReturnType = typename XprType::CoeffReturnType;
  using PacketReturnType = typename PacketType<CoeffReturnType, Device>::type;
  static constexpr int PacketSize = internal::unpacket_traits<PacketReturnType>::size;
  using Storage = StorageMemory<CoeffReturnType, Device>;
  using EvaluatorPointerType = typename Storage::Type;

  static constexpr int Layout = TensorEvaluator<ArgType, Device>::Layout;
  enum {
    IsAligned = false,
    PacketAccess = TensorEvaluator<ArgType, Device>::PacketAccess,
    BlockAccess = false,
    PreferBlockAccess = TensorEvaluator<ArgType, Device>::PreferBlockAccess,
    CoordAccess = false,
    RawAccess = false
  };

  //===- Tensor block evaluation strategy (see TensorBlock.h) -------------===//
  using TensorBlock = internal::TensorBlockNotImplemented;
  //===--------------------------------------------------------------------===//

  EIGEN_STRONG_INLINE TensorEvaluator(const XprType& op, const Device& device)
      : m_impl(op.expression(), device), m_traceDim(1), m_traceStride(0) {
    EIGEN_STATIC_ASSERT((NumOutputDims >= 0), YOU_MADE_A_PROGRAMMING_MISTAKE);
    EIGEN_STATIC_ASSERT((NumReducedDims >= 2) || ((NumReducedDims == 0) && (NumInputDims == 0)),
                        YOU_MADE_A_PROGRAMMING_MISTAKE);

    const auto& input_dims = m_impl.dimensions();
    // The emulated array's default constructor leaves its elements uninitialized.
    array<bool, static_cast<std::size_t>(NumInputDims)> reduced;
    for (std::size_t i = 0; i < NumInputDims; ++i) reduced[i] = false;
    for (std::size_t i = 0; i < NumReducedDims; ++i) {
      const auto axis = internal::dimension_at(op.dims(), i);
      eigen_assert(axis >= 0 && axis < NumInputDims);
      const auto dim = static_cast<std::size_t>(axis);
      eigen_assert(!reduced[dim]);
      reduced[dim] = true;
      if (i == 0) {
        m_traceDim = internal::dimension_at(input_dims, dim);
      } else {
        eigen_assert(internal::dimension_at(input_dims, dim) == m_traceDim);
      }
    }

    std::size_t output = 0;
    bool empty = m_traceDim == 0;
    for (std::size_t i = 0; i < NumInputDims; ++i) {
      if (!reduced[i]) {
        const Index extent = internal::dimension_at(input_dims, i);
        m_dimensions[output++] = extent;
        empty |= extent == 0;
      }
    }
    // Empty tensors can have unrepresentable partial products.
    if (empty) {
      m_preservedStrides = Dimensions();
      m_outputStrides = Dimensions();
      return;
    }
    const auto input_strides = internal::strides_impl<Layout, Index, NumInputDims>(input_dims);
    output = 0;
    for (std::size_t i = 0; i < NumInputDims; ++i) {
      if (reduced[i]) {
        // A singleton diagonal never advances, and its stride sum need not fit in Index.
        if (m_traceDim > 1) m_traceStride += input_strides[i];
      } else {
        m_preservedStrides[output++] = input_strides[i];
      }
    }
    m_outputStrides = internal::strides<Layout>(m_dimensions);
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Dimensions& dimensions() const { return m_dimensions; }

#ifdef EIGEN_USE_THREADS
  template <typename EvalSubExprsCallback>
  EIGEN_STRONG_INLINE void evalSubExprsIfNeededAsync(EvaluatorPointerType, EvalSubExprsCallback done) {
    m_impl.evalSubExprsIfNeededAsync(nullptr, [done](bool) { done(true); });
  }
#endif  // EIGEN_USE_THREADS

  EIGEN_STRONG_INLINE bool evalSubExprsIfNeeded(EvaluatorPointerType /*data*/) {
    m_impl.evalSubExprsIfNeeded(nullptr);
    return true;
  }

  EIGEN_DEVICE_FUNC EvaluatorPointerType data() const { return nullptr; }

  EIGEN_STRONG_INLINE void cleanup() { m_impl.cleanup(); }

  // Both coeff() and packet() read the argument one coefficient at a time: m_traceDim reads per output coefficient,
  // after one div/mul/add per preserved dimension to locate the first one.
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE TensorOpCost costPerCoeff(bool /*vectorized*/) const {
    const double compute_cost =
        NumOutputDims *
            (TensorOpCost::DivCost<Index>() + TensorOpCost::MulCost<Index>() + TensorOpCost::AddCost<Index>()) +
        static_cast<double>(m_traceDim) * (TensorOpCost::AddCost<Scalar>() + TensorOpCost::AddCost<Index>());
    return m_impl.costPerCoeff(false) * static_cast<double>(m_traceDim) + TensorOpCost(0, 0, compute_cost);
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE CoeffReturnType coeff(Index index) const {
    // Initialize the result
    CoeffReturnType result = internal::cast<int, CoeffReturnType>(0);
    if (m_traceDim == 0) return result;
    const Index start = firstInput(index);
    // Avoid the reduction loop for a two-entry diagonal. Keep the usual accumulation order.
    if (m_traceDim == 2) {
      result += m_impl.coeff(start);
      result += m_impl.coeff(static_cast<Index>(start + m_traceStride));
      return result;
    }
    for (Index i = 0; i < m_traceDim; ++i) {
      result += m_impl.coeff(static_cast<Index>(start + i * m_traceStride));
    }
    return result;
  }

  template <int LoadMode>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE PacketReturnType packet(Index index) const {
    eigen_assert(index + PacketSize - 1 < dimensions().TotalSize());

    EIGEN_ALIGN_MAX std::remove_const_t<CoeffReturnType> values[static_cast<std::size_t>(PacketSize)];
    for (int i = 0; i < PacketSize; ++i) {
      values[i] = coeff(static_cast<Index>(index + i));
    }
    PacketReturnType result = internal::ploadt<PacketReturnType, LoadMode>(values);
    return result;
  }

 protected:
  // Given the output index, finds the first index in the input tensor used to compute the trace
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Index firstInput(Index index) const { return firstInputImpl(index); }

  template <int ND = NumOutputDims>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::enable_if_t<ND == 0, Index> firstInputImpl(Index /*index*/) const {
    return 0;
  }

  template <int ND = NumOutputDims>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::enable_if_t<(ND > 0), Index> firstInputImpl(Index index) const {
    // Keep intermediate products in the promoted type for narrow indices.
    using Offset = decltype(index * index);
    Offset remaining = index;
    Offset startInput = 0;
    constexpr bool ColMajorLayout = static_cast<int>(Layout) == static_cast<int>(ColMajor);
    for (std::size_t i = 0; i + 1 < ND; ++i) {
      const std::size_t axis = ColMajorLayout ? ND - 1 - i : i;
      const Offset idx = remaining / m_outputStrides[axis];
      startInput += idx * m_preservedStrides[axis];
      remaining -= idx * m_outputStrides[axis];
    }
    return static_cast<Index>(startInput + remaining * m_preservedStrides[ColMajorLayout ? 0 : ND - 1]);
  }

  Dimensions m_dimensions;
  TensorEvaluator<ArgType, Device> m_impl;
  Index m_traceDim;
  Index m_traceStride;
  array<Index, static_cast<std::size_t>(NumOutputDims)> m_outputStrides;
  array<Index, static_cast<std::size_t>(NumOutputDims)> m_preservedStrides;
};

}  // End namespace Eigen

#endif  // EIGEN_TENSOR_TENSOR_TRACE_H
