// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "../Eigen/Core"

int main() {
  const Eigen::Array4d a = Eigen::Array4d::Ones();
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  const Eigen::Array4f c = Eigen::Array4f::Ones();
#else
  const Eigen::Array4d c = Eigen::Array4d::Ones();
#endif
  return a.madd(a, c)(0) > 0;
}
