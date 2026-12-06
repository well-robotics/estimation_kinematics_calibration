/// Least squares on a chain of nodes by one sweep of QR factorizations (problems/elimination.py;
/// docs/contact_aided_mhe.md, Solving one window and Sliding the window), every buffer allocated at construction:
///
///     [A_jj, A_{j,j+1}, e_j] = O_j [[R_jj, R_{j,j+1}, d_j], [0, R'_{j+1}, d'_{j+1}]]
///     delta_k = -R_kk^-1 d_k
///     delta_j = -R_jj^-1 (d_j + R_{j,j+1} delta_{j+1})
///     |A delta|^2 = sum_j |d_j|^2
///     Cov(delta_k) = (R_kk^T R_kk)^-1
///
/// A family fills one node's rows at a time, after the rows carried from the node before; eliminating the oldest node
/// alone, from the factors that touch it, is the marginalization (each kernel's marginalize). A pivot of a node not
/// above 1e-10 of its largest, or not a number, is a failure. The family's coordinates set which pivots these are:
/// Hartley's body-frame increments have other pivots than the left ones of problems/elimination.py, at the same
/// threshold (docs/solvers.md).
#pragma once

#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

#include <Eigen/Dense>

#include "legged/config.hpp"

namespace legged {

struct AlignedFree {
  void operator()(double *p) const { std::free(p); }
};

/// A zeroed buffer of doubles on a 64-byte boundary. Eigen's vectorized loops on a view of dynamic size peel by the
/// address, so two buffers on the same boundary give the same rounding, bit for bit, whatever else the process holds.
using AlignedDoubles = std::unique_ptr<double[], AlignedFree>;

inline AlignedDoubles aligned_doubles(size_t n) {
  const size_t bytes = (n * sizeof(double) + 63) / 64 * 64;
  void *p = std::aligned_alloc(64, bytes);
  if (p == nullptr) throw std::bad_alloc();
  std::memset(p, 0, bytes);
  return AlignedDoubles(static_cast<double *>(p));
}

inline constexpr double kPivotTolerance = 1e-10;  // problems/elimination.py PIVOT_TOLERANCE

/// A dense QR of one node's rows, in place: Eigen's unblocked Householder QR on a view of the matrix, its coefficients
/// and workspace held here at their largest size, so that it allocates nothing (Eigen's blocked QR allocates from 48
/// reflectors on, and a node of B1's window has 55 columns).
class NodeQr {
 public:
  /// Factorizes the leading rows and columns of a column-major matrix in place: on return its upper triangle holds R,
  /// and below it the Householder vectors, which no caller reads.
  /// Args:
  ///     - M: the rows, lda = kMaxRows, padded with zero rows by the caller up to the columns before the residual
  ///     - rows, columns: its size
  void factorize(double *M, int rows, int columns);

 private:
  Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxColumns, 1> h_;
  Eigen::Matrix<double, kMaxColumns, 1> work_;
};

/// The chain's factorization of one linearization.
class ChainQr {
 public:
  /// Args:
  ///     - capacity: the most nodes a window holds
  explicit ChainQr(int capacity);
  ChainQr(const ChainQr &) = delete;
  ChainQr &operator=(const ChainQr &) = delete;

  /// Starts a sweep over n nodes.
  void begin(int n);

  /// Returns the matrix of node j, kMaxRows rows, its leading rows and columns zero and the rows carried from the node
  /// before in place, and sets where the family's rows start.
  /// Args:
  ///     - j: the node, in order
  ///     - d, dn: its increment's size and the next node's, 0 at the last
  ///     - rows: the family's rows on this node
  /// Returns:
  ///     - column-major, lda = kMaxRows; columns d + dn is the residual
  double *open(int j, int d, int dn, int rows);

  /// Returns the row the family writes from, after the carried ones.
  int first_row() const { return carried_rows_; }

  /// Factorizes the open node.
  /// Returns:
  ///     - false on a pivot not above the tolerance
  bool close();

  /// Solves for the increments, once every node is closed.
  /// Returns:
  ///     - false on an entry of the step that is not finite
  bool back_substitute();

  /// Returns the increment of node j, shape (d_j,).
  const double *step(int j) const { return &step_[static_cast<size_t>(j) * kMaxDim]; }

  /// Returns |A delta| of the step.
  double step_norm() const;

  /// Returns R^T R inverse of the last node, symmetrized.
  /// Args:
  ///     - P: its covariance in this family's coordinates, resized to (d, d)
  void newest_covariance(MatD &P) const;

  /// Returns |R (x)| of any increment, the distance in this linearization's metric (problems/elimination.py metric).
  /// Args:
  ///     - x: the increments, kMaxDim apart, shape (n kMaxDim,)
  /// Returns:
  ///     - the distance
  double metric(const double *x) const;

  /// Returns the size of node j.
  int dim(int j) const { return dims_[j]; }

  /// Returns the upper triangle R_jj, kMaxDim apart.
  const double *r_diag(int j) const { return &r_diag_[static_cast<size_t>(j) * kMaxDim * kMaxDim]; }

  /// Returns R_{j,j+1}, kMaxDim apart.
  const double *r_next(int j) const { return &r_next_[static_cast<size_t>(j) * kMaxDim * kMaxDim]; }

  /// Returns d_j.
  const double *rhs(int j) const { return &rhs_[static_cast<size_t>(j) * kMaxDim]; }

  /// Returns the smallest pivot of any node over the largest of that node (pivots_hold's ratio): how near a window
  /// came to a failure (tests/inference/gn/test_numerics.py). Not a number after a sweep that failed: its nodes
  /// hold no pivots.
  double pivot_ratio() const;

 private:
  int capacity_, n_ = 0, j_ = 0, closed_ = 0, d_ = 0, dn_ = 0, rows_ = 0, carried_rows_ = 0;
  NodeQr qr_;
  std::unique_ptr<int[]> dims_;
  AlignedDoubles r_diag_, r_next_, rhs_, step_, matrix_, carry_, carry_d_;
};

/// Returns whether every pivot of a triangular matrix lies above the tolerance of the largest (problems/elimination.py
/// _check): a pivot that is not a number fails.
/// Args:
///     - R: upper triangular, lda rows apart
///     - d: its size
///     - lda: its leading dimension
bool pivots_hold(const double *R, int d, int lda);

}  // namespace legged
