# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

# Sourced by the job. Installs into the checkout, not /usr/local, which can be read-only on a self-hosted runner, and
# puts that bin/ first on PATH, where the doc target looks for doxygen.
# Only the end of the output of Doxygen's own build is shown, and only when it fails.
echo "Building Doxygen $1"
doxygen_log=$(mktemp)
{
  git clone --depth 1 --branch $1 https://github.com/doxygen/doxygen.git &&
  cmake -B doxygen/.build -G Ninja                                 \
    -DCMAKE_CXX_COMPILER=${EIGEN_CI_CXX_COMPILER}                  \
    -DCMAKE_C_COMPILER=${EIGEN_CI_C_COMPILER}                      \
    -DCMAKE_INSTALL_PREFIX="${PWD}/doxygen/.install"               \
    doxygen &&
  cmake --build doxygen/.build -t install
} > "${doxygen_log}" 2>&1 || { tail -n 200 "${doxygen_log}"; exit 1; }
rm -f "${doxygen_log}"
export PATH="${PWD}/doxygen/.install/bin:${PATH}"
