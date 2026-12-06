/// The chain's sweep: cpp/include/legged/core/chain_qr.hpp.
#include "legged/core/chain_qr.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace legged {

void NodeQr::factorize(double *M, int rows, int columns) {
  Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>> A(M, rows, columns, Eigen::OuterStride<>(kMaxRows));
  h_.resize(std::min(rows, columns));
  Eigen::internal::householder_qr_inplace_unblocked(A, h_, work_.data());
}

bool pivots_hold(const double *R, int d, int lda) {
  double largest = 0.0;
  for (int i = 0; i < d; ++i) {
    const double p = std::abs(R[i + static_cast<size_t>(i) * lda]);
    if (std::isnan(p)) return false;
    if (p > largest) largest = p;
  }
  const double floor = kPivotTolerance * largest;
  for (int i = 0; i < d; ++i)
    if (!(std::abs(R[i + static_cast<size_t>(i) * lda]) > floor)) return false;
  return d == 0 || std::isfinite(largest);
}

ChainQr::ChainQr(int capacity)
    : capacity_(capacity),
      dims_(new int[capacity]),
      r_diag_(aligned_doubles(static_cast<size_t>(capacity) * kMaxDim * kMaxDim)),
      r_next_(aligned_doubles(static_cast<size_t>(capacity) * kMaxDim * kMaxDim)),
      rhs_(aligned_doubles(static_cast<size_t>(capacity) * kMaxDim)),
      step_(aligned_doubles(static_cast<size_t>(capacity) * kMaxDim)),
      matrix_(aligned_doubles(static_cast<size_t>(kMaxRows) * kMaxColumns)),
      carry_(aligned_doubles(static_cast<size_t>(kMaxDim) * kMaxDim)),
      carry_d_(aligned_doubles(kMaxDim)) {}

void ChainQr::begin(int n) {
  n_ = n;
  j_ = -1;
  closed_ = 0;
  carried_rows_ = 0;
}

double *ChainQr::open(int j, int d, int dn, int rows) {
  j_ = j;
  d_ = d;
  dn_ = dn;
  dims_[j] = d;
  const int columns = d + dn + 1;
  const int carried = j == 0 ? 0 : d;
  rows_ = carried + rows;
  carried_rows_ = carried;
  double *M = matrix_.get();
  const int total = std::max(rows_, d + dn);
  for (int c = 0; c < columns; ++c) std::memset(M + static_cast<size_t>(c) * kMaxRows, 0, sizeof(double) * total);
  if (carried) {
    for (int c = 0; c < d; ++c)
      std::memcpy(M + static_cast<size_t>(c) * kMaxRows, &carry_[static_cast<size_t>(c) * kMaxDim],
                  sizeof(double) * (c + 1));
    std::memcpy(M + static_cast<size_t>(d + dn) * kMaxRows, carry_d_.get(), sizeof(double) * d);
  }
  return M;
}

bool ChainQr::close() {
  const int columns = d_ + dn_ + 1, residual = d_ + dn_;
  double *M = matrix_.get();
  qr_.factorize(M, std::max(rows_, d_ + dn_), columns);
  if (!pivots_hold(M, d_, kMaxRows)) return false;
  double *diag = &r_diag_[static_cast<size_t>(j_) * kMaxDim * kMaxDim];
  double *next = &r_next_[static_cast<size_t>(j_) * kMaxDim * kMaxDim];
  for (int c = 0; c < d_; ++c) {
    const double *column = M + static_cast<size_t>(c) * kMaxRows;
    double *to = diag + static_cast<size_t>(c) * kMaxDim;
    std::memcpy(to, column, sizeof(double) * (c + 1));
    std::memset(to + c + 1, 0, sizeof(double) * (d_ - c - 1));
  }
  for (int c = 0; c < dn_; ++c)
    std::memcpy(next + static_cast<size_t>(c) * kMaxDim, M + static_cast<size_t>(d_ + c) * kMaxRows,
                sizeof(double) * d_);
  std::memcpy(&rhs_[static_cast<size_t>(j_) * kMaxDim], M + static_cast<size_t>(residual) * kMaxRows,
              sizeof(double) * d_);
  for (int c = 0; c < dn_; ++c)
    std::memcpy(&carry_[static_cast<size_t>(c) * kMaxDim], M + static_cast<size_t>(d_ + c) * kMaxRows + d_,
                sizeof(double) * (c + 1));
  std::memcpy(carry_d_.get(), M + static_cast<size_t>(residual) * kMaxRows + d_, sizeof(double) * dn_);
  closed_ = j_ + 1;
  return true;
}

bool ChainQr::back_substitute() {
  for (int j = n_ - 1; j >= 0; --j) {
    const int d = dims_[j];
    double *x = &step_[static_cast<size_t>(j) * kMaxDim];
    const double *d_j = &rhs_[static_cast<size_t>(j) * kMaxDim];
    const double *R = &r_diag_[static_cast<size_t>(j) * kMaxDim * kMaxDim];
    for (int r = 0; r < d; ++r) x[r] = d_j[r];
    if (j + 1 < n_) {
      const int dn = dims_[j + 1];
      const double *next = &r_next_[static_cast<size_t>(j) * kMaxDim * kMaxDim];
      const double *x_next = &step_[static_cast<size_t>(j + 1) * kMaxDim];
      for (int c = 0; c < dn; ++c) {
        const double *column = next + static_cast<size_t>(c) * kMaxDim;
        const double v = x_next[c];
        for (int r = 0; r < d; ++r) x[r] += column[r] * v;
      }
    }
    for (int c = d - 1; c >= 0; --c) {
      const double *column = R + static_cast<size_t>(c) * kMaxDim;
      x[c] /= column[c];
      const double v = x[c];
      for (int r = 0; r < c; ++r) x[r] -= column[r] * v;
    }
    for (int r = 0; r < d; ++r) {
      x[r] = -x[r];
      if (!std::isfinite(x[r])) return false;
    }
  }
  return true;
}

double ChainQr::pivot_ratio() const {
  if (n_ <= 0 || closed_ < n_) return std::numeric_limits<double>::quiet_NaN();
  double out = 1.0;
  for (int j = 0; j < n_; ++j) {
    const double *R = r_diag(j);
    double smallest = std::numeric_limits<double>::infinity(), largest = 0.0;
    for (int i = 0; i < dims_[j]; ++i) {
      const double p = std::abs(R[i + static_cast<size_t>(i) * kMaxDim]);
      smallest = std::min(smallest, p);
      largest = std::max(largest, p);
    }
    if (largest > 0.0) out = std::min(out, smallest / largest);
  }
  return out;
}

double ChainQr::step_norm() const {
  double total = 0.0;
  for (int j = 0; j < n_; ++j) {
    const double *v = &rhs_[static_cast<size_t>(j) * kMaxDim];
    for (int r = 0; r < dims_[j]; ++r) total += v[r] * v[r];
  }
  return std::sqrt(total);
}

void ChainQr::newest_covariance(MatD &P) const {
  const int k = n_ - 1, d = dims_[k];
  const Eigen::Map<const Eigen::Matrix<double, kMaxDim, kMaxDim>> R(r_diag(k));
  MatD Ri = MatD::Identity(d, d);
  R.topLeftCorner(d, d).triangularView<Eigen::Upper>().solveInPlace(Ri);
  P.resize(d, d);
  P.noalias() = Ri * Ri.transpose();
  P = (0.5 * (P + P.transpose())).eval();
}

double ChainQr::metric(const double *x) const {
  double total = 0.0;
  for (int j = 0; j < n_; ++j) {
    const int d = dims_[j];
    const double *R = r_diag(j);
    const double *here = x + static_cast<size_t>(j) * kMaxDim;
    double row[kMaxDim] = {0.0};
    for (int c = 0; c < d; ++c)
      for (int r = 0; r <= c; ++r) row[r] += R[r + static_cast<size_t>(c) * kMaxDim] * here[c];
    if (j + 1 < n_) {
      const double *next = r_next(j);
      const double *there = x + static_cast<size_t>(j + 1) * kMaxDim;
      for (int c = 0; c < dims_[j + 1]; ++c)
        for (int r = 0; r < d; ++r) row[r] += next[r + static_cast<size_t>(c) * kMaxDim] * there[c];
    }
    for (int r = 0; r < d; ++r) total += row[r] * row[r];
  }
  return std::sqrt(total);
}

}  // namespace legged
