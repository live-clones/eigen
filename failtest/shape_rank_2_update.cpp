// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0
#include <Eigen/Core>
int main() {
  Eigen::MatrixXd value = Eigen::MatrixXd::Zero(4, 4);
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  // As many coefficients as a valid vector.
  Eigen::Matrix2d u;
#else
  Eigen::Vector4d u;
#endif
  u.setZero();
  value.selfadjointView<Eigen::Lower>().rankUpdate(u, u);
}
