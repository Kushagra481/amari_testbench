// Performance-critical estimation and planning routines, exposed to Python.
//
// Conventions
//   T_cw            world-to-camera transform, x_c = R * x_w + t
//   xi = [rho, phi] pose increment, applied on the left: T <- exp(xi) * T
//   K               (fx, fy, cx, cy)
//
// Everything here is deterministic: no threads and no random numbers.

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <Eigen/Dense>

namespace py = pybind11;

using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix26d = Eigen::Matrix<double, 2, 6>;
using Matrix23d = Eigen::Matrix<double, 2, 3>;
using Matrix63d = Eigen::Matrix<double, 6, 3>;
using RowMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

namespace {

constexpr double kMinDepth = 0.05;

struct Pose {
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
};

Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d m;
  m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return m;
}

// SE(3) exponential map.
Pose exp_se3(const Vector6d& xi) {
  const Eigen::Vector3d rho = xi.head<3>(), phi = xi.tail<3>();
  const double theta = phi.norm();
  const Eigen::Matrix3d W = skew(phi);

  // Taylor expansions avoid 0/0 for tiny rotations.
  double a, b, c;
  if (theta < 1e-6) {
    a = 1.0 - theta * theta / 6.0;
    b = 0.5 - theta * theta / 24.0;
    c = 1.0 / 6.0 - theta * theta / 120.0;
  } else {
    a = std::sin(theta) / theta;
    b = (1.0 - std::cos(theta)) / (theta * theta);
    c = (theta - std::sin(theta)) / (theta * theta * theta);
  }

  Pose out;
  out.R = Eigen::Matrix3d::Identity() + a * W + b * W * W;
  out.t = (Eigen::Matrix3d::Identity() + b * W + c * W * W) * rho;
  return out;
}

Pose compose(const Pose& a, const Pose& b) { return {a.R * b.R, a.R * b.t + a.t}; }

Pose from_matrix(const Eigen::Matrix4d& m) { return {m.topLeftCorner<3, 3>(), m.topRightCorner<3, 1>()}; }

Eigen::Matrix4d to_matrix(const Pose& p) {
  Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
  // Repeated increments accumulate rounding, so project back onto SO(3).
  m.topLeftCorner<3, 3>() = Eigen::Quaterniond(p.R).normalized().toRotationMatrix();
  m.topRightCorner<3, 1>() = p.t;
  return m;
}

// Residual and Jacobians of one pinhole observation. Returns false when the
// point is not safely in front of the camera.
bool project(const Pose& T, const Eigen::Vector4d& K, const Eigen::Vector3d& X, const Eigen::Vector2d& uv,
             Eigen::Vector2d& residual, Matrix26d& J_pose, Matrix23d& J_point) {
  const Eigen::Vector3d p = T.R * X + T.t;
  if (p.z() < kMinDepth) return false;

  const double iz = 1.0 / p.z();
  residual << K[0] * p.x() * iz + K[2] - uv.x(), K[1] * p.y() * iz + K[3] - uv.y();

  Matrix23d J;
  J << K[0] * iz, 0, -K[0] * p.x() * iz * iz, 0, K[1] * iz, -K[1] * p.y() * iz * iz;
  J_pose.leftCols<3>() = J;
  J_pose.rightCols<3>() = -J * skew(p);
  J_point = J * T.R;
  return true;
}

double huber_cost(double e, double delta) { return e <= delta ? 0.5 * e * e : delta * (e - 0.5 * delta); }
double huber_weight(double e, double delta) { return e <= delta ? 1.0 : delta / e; }

void require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}

// ---------------------------------------------------------------------------
// Pose-only refinement
// ---------------------------------------------------------------------------

// Minimize sum_i w_i * huber(|pi(T X_i) - u_i|) with Levenberg-Marquardt.
//
// Returns the pose, the reprojection error in pixels per point (infinity if
// behind the camera), and the 6x6 information matrix J^T W J at the solution
// for unit pixel noise. Down-weighted outliers contribute accordingly less.
std::tuple<Eigen::Matrix4d, Eigen::VectorXd, Matrix6d> refine_pose(
    const Eigen::Matrix4d& T_cw, const RowMatrixXd& points, const RowMatrixXd& pixels,
    const Eigen::VectorXd& weights, const Eigen::Vector4d& K, double huber, int iterations) {
  const Eigen::Index n = points.rows();
  require(points.cols() == 3 && pixels.cols() == 2, "points must be (N, 3) and pixels (N, 2)");
  require(pixels.rows() == n && weights.size() == n, "points, pixels and weights differ in length");

  auto linearize = [&](const Pose& T, Matrix6d* H, Vector6d* g, Eigen::VectorXd* errors) {
    double cost = 0.0;
    if (H) H->setZero(), g->setZero();
    for (Eigen::Index i = 0; i < n; ++i) {
      Eigen::Vector2d r;
      Matrix26d Jp;
      Matrix23d Jx;
      if (!project(T, K, points.row(i).transpose(), pixels.row(i).transpose(), r, Jp, Jx)) {
        // A fixed penalty stops the solver from hiding points behind the camera.
        cost += weights[i] * huber_cost(100.0, huber);
        if (errors) (*errors)[i] = std::numeric_limits<double>::infinity();
        continue;
      }
      const double e = r.norm(), w = weights[i] * huber_weight(e, huber);
      cost += weights[i] * huber_cost(e, huber);
      if (errors) (*errors)[i] = e;
      if (H) {
        H->noalias() += w * Jp.transpose() * Jp;
        g->noalias() += w * Jp.transpose() * r;
      }
    }
    return cost;
  };

  Pose T = from_matrix(T_cw);
  Matrix6d H;
  Vector6d g;
  double lambda = 1e-4;
  double cost = linearize(T, &H, &g, nullptr);

  for (int k = 0; k < iterations; ++k) {
    Matrix6d damped = H;
    damped.diagonal() += lambda * H.diagonal() + Vector6d::Constant(1e-9);
    const Vector6d step = damped.ldlt().solve(-g);
    if (!step.allFinite()) break;

    const Pose candidate = compose(exp_se3(step), T);
    const double candidate_cost = linearize(candidate, nullptr, nullptr, nullptr);
    if (candidate_cost < cost) {
      const bool converged = cost - candidate_cost < 1e-9 * cost;
      T = candidate;
      cost = linearize(T, &H, &g, nullptr);
      lambda = std::max(lambda * 0.1, 1e-9);
      if (converged || step.norm() < 1e-9) break;
    } else {
      lambda *= 10.0;
      if (lambda > 1e6) break;
    }
  }

  Eigen::VectorXd errors(n);
  linearize(T, &H, &g, &errors);
  return {to_matrix(T), errors, H};
}

// ---------------------------------------------------------------------------
// Local bundle adjustment
// ---------------------------------------------------------------------------

// Jointly refine poses and points with a Schur-complement LM solver.
//
// Two residual types are used:
//   reprojection   (pi(T_c X_p) - u)                     [pixels]
//   depth prior    (log z_c(X_p) - log d) * prior_scale  [scaled to pixels]
//
// Reprojection alone leaves the monocular scale free. The depth priors, which
// come from a learned single-image network, keep it from drifting.
std::tuple<std::vector<Eigen::Matrix4d>, RowMatrixXd, double, double> bundle_adjust(
    const std::vector<Eigen::Matrix4d>& poses, const std::vector<bool>& fixed, const RowMatrixXd& points,
    const Eigen::VectorXi& camera_index, const Eigen::VectorXi& point_index, const RowMatrixXd& pixels,
    const Eigen::VectorXd& weights, const Eigen::VectorXd& prior_depth, double prior_scale,
    const Eigen::Vector4d& K, double huber, int iterations) {
  const int num_cameras = static_cast<int>(poses.size());
  const Eigen::Index num_points = points.rows(), num_obs = camera_index.size();

  require(static_cast<int>(fixed.size()) == num_cameras, "one fixed flag per pose is required");
  require(points.cols() == 3 && pixels.cols() == 2, "points must be (P, 3) and pixels (O, 2)");
  require(point_index.size() == num_obs && pixels.rows() == num_obs && weights.size() == num_obs &&
              prior_depth.size() == num_obs,
          "observation arrays differ in length");
  require(std::find(fixed.begin(), fixed.end(), true) != fixed.end(), "at least one pose must be fixed");
  for (Eigen::Index o = 0; o < num_obs; ++o) {
    require(camera_index[o] >= 0 && camera_index[o] < num_cameras && point_index[o] >= 0 &&
                point_index[o] < num_points,
            "observation index out of range");
  }

  // Fixed cameras get no slot in the reduced system.
  std::vector<int> slot(num_cameras, -1);
  int num_free = 0;
  for (int c = 0; c < num_cameras; ++c)
    if (!fixed[c]) slot[c] = num_free++;

  std::vector<std::vector<Eigen::Index>> observations(num_points);
  for (Eigen::Index o = 0; o < num_obs; ++o) observations[point_index[o]].push_back(o);

  struct Linearized {
    bool valid = false;
    double cost = 0.0;
    Matrix6d Hcc;
    Matrix63d Hcp;
    Eigen::Matrix3d Hpp;
    Vector6d gc;
    Eigen::Vector3d gp;
  };

  auto evaluate = [&](const std::vector<Pose>& T, const RowMatrixXd& X, Eigen::Index o, bool derivatives) {
    Linearized out;
    Eigen::Vector2d r;
    Matrix26d Jp;
    Matrix23d Jx;
    const Pose& pose = T[camera_index[o]];
    const Eigen::Vector3d x = X.row(point_index[o]).transpose();
    if (!project(pose, K, x, pixels.row(o).transpose(), r, Jp, Jx)) {
      out.cost = weights[o] * huber_cost(100.0, huber);
      return out;
    }
    out.valid = true;
    const double e = r.norm(), w = weights[o] * huber_weight(e, huber);
    out.cost = weights[o] * huber_cost(e, huber);
    if (derivatives) {
      out.Hcc = w * Jp.transpose() * Jp;
      out.Hcp = w * Jp.transpose() * Jx;
      out.Hpp = w * Jx.transpose() * Jx;
      out.gc = w * Jp.transpose() * r;
      out.gp = w * Jx.transpose() * r;
    }

    if (prior_depth[o] > 0.0 && prior_scale > 0.0) {
      const Eigen::Vector3d p = pose.R * x + pose.t;
      const double rd = prior_scale * std::log(p.z() / prior_depth[o]);
      const double ed = std::abs(rd), wd = weights[o] * huber_weight(ed, huber);
      out.cost += weights[o] * huber_cost(ed, huber);
      if (derivatives) {
        const Eigen::RowVector3d dz(0, 0, prior_scale / p.z());
        Eigen::Matrix<double, 1, 6> Jc;
        Jc << dz, -dz * skew(p);
        const Eigen::RowVector3d Jd = dz * pose.R;
        out.Hcc += wd * Jc.transpose() * Jc;
        out.Hcp += wd * Jc.transpose() * Jd;
        out.Hpp += wd * Jd.transpose() * Jd;
        out.gc += wd * Jc.transpose() * rd;
        out.gp += wd * Jd.transpose() * rd;
      }
    }
    return out;
  };

  auto total_cost = [&](const std::vector<Pose>& T, const RowMatrixXd& X) {
    double cost = 0.0;
    for (Eigen::Index o = 0; o < num_obs; ++o) cost += evaluate(T, X, o, false).cost;
    return cost;
  };

  std::vector<Pose> T;
  for (const auto& m : poses) T.push_back(from_matrix(m));
  RowMatrixXd X = points;

  const double initial_cost = total_cost(T, X);
  double cost = initial_cost, lambda = 1e-3;

  for (int iteration = 0; iteration < iterations; ++iteration) {
    std::vector<Linearized> terms(num_obs);
    for (Eigen::Index o = 0; o < num_obs; ++o) terms[o] = evaluate(T, X, o, true);

    bool improved = false;
    double decrease = 0.0;

    // Retry with more damping until a step helps; the linearization is reused.
    for (int attempt = 0; attempt < 6 && !improved; ++attempt) {
      Eigen::MatrixXd S = Eigen::MatrixXd::Zero(6 * num_free, 6 * num_free);
      Eigen::VectorXd b = Eigen::VectorXd::Zero(6 * num_free);
      std::vector<Eigen::Matrix3d> Hpp_inverse(num_points, Eigen::Matrix3d::Zero());
      std::vector<Eigen::Vector3d> gp(num_points, Eigen::Vector3d::Zero());

      for (Eigen::Index o = 0; o < num_obs; ++o) {
        const int s = slot[camera_index[o]];
        if (!terms[o].valid || s < 0) continue;
        Matrix6d H = terms[o].Hcc;
        H.diagonal() *= 1.0 + lambda;
        S.block<6, 6>(6 * s, 6 * s) += H;
        b.segment<6>(6 * s) -= terms[o].gc;
      }

      // Eliminate each point: S -= Hcp Hpp^-1 Hpc.
      for (Eigen::Index p = 0; p < num_points; ++p) {
        Eigen::Matrix3d Hpp = Eigen::Matrix3d::Zero();
        for (Eigen::Index o : observations[p]) {
          if (!terms[o].valid) continue;
          Hpp += terms[o].Hpp;
          gp[p] += terms[o].gp;
        }
        Hpp.diagonal() *= 1.0 + lambda;
        Hpp.diagonal().array() += 1e-6;
        Hpp_inverse[p] = Hpp.inverse();

        for (Eigen::Index i : observations[p]) {
          const int si = slot[camera_index[i]];
          if (!terms[i].valid || si < 0) continue;
          const Matrix63d Y = terms[i].Hcp * Hpp_inverse[p];
          b.segment<6>(6 * si) += Y * gp[p];
          for (Eigen::Index j : observations[p]) {
            const int sj = slot[camera_index[j]];
            if (!terms[j].valid || sj < 0) continue;
            S.block<6, 6>(6 * si, 6 * sj) -= Y * terms[j].Hcp.transpose();
          }
        }
      }

      S.diagonal().array() += 1e-9;
      const Eigen::VectorXd dc = num_free ? Eigen::VectorXd(S.ldlt().solve(b)) : Eigen::VectorXd();
      if (num_free && !dc.allFinite()) {
        lambda *= 10.0;
        continue;
      }

      std::vector<Pose> T_new = T;
      for (int c = 0; c < num_cameras; ++c)
        if (slot[c] >= 0) T_new[c] = compose(exp_se3(dc.segment<6>(6 * slot[c])), T[c]);

      RowMatrixXd X_new = X;
      for (Eigen::Index p = 0; p < num_points; ++p) {
        Eigen::Vector3d rhs = -gp[p];
        for (Eigen::Index o : observations[p]) {
          const int s = slot[camera_index[o]];
          if (terms[o].valid && s >= 0) rhs -= terms[o].Hcp.transpose() * dc.segment<6>(6 * s);
        }
        X_new.row(p) += (Hpp_inverse[p] * rhs).transpose();
      }

      const double new_cost = total_cost(T_new, X_new);
      if (std::isfinite(new_cost) && new_cost < cost) {
        decrease = cost - new_cost;
        T = std::move(T_new);
        X = std::move(X_new);
        cost = new_cost;
        lambda = std::max(lambda * 0.2, 1e-8);
        improved = true;
      } else {
        lambda *= 10.0;
      }
    }
    if (!improved || decrease < 1e-6 * cost) break;
  }

  std::vector<Eigen::Matrix4d> refined;
  for (int c = 0; c < num_cameras; ++c) refined.push_back(fixed[c] ? poses[c] : to_matrix(T[c]));
  return {refined, X, initial_cost, cost};
}

// ---------------------------------------------------------------------------
// A* on a 3D grid (use a depth of 1 for 2D)
// ---------------------------------------------------------------------------

// ``cost`` holds the traversal cost per cell: >= 1 if traversable, 0 if blocked.
// Moving between neighbours costs their distance times the mean of both cells.
// The Euclidean heuristic is admissible because costs are at least 1.
//
// Returns the path including both ends (empty if none exists) and the number
// of expanded cells.
std::pair<std::vector<std::array<int, 3>>, std::int64_t> astar(
    const py::array_t<float, py::array::c_style | py::array::forcecast>& cost, std::array<int, 3> start,
    std::array<int, 3> goal) {
  require(cost.ndim() == 3, "cost must be a 3D array");
  const auto grid = cost.unchecked<3>();
  const std::array<int, 3> shape = {static_cast<int>(cost.shape(0)), static_cast<int>(cost.shape(1)),
                                    static_cast<int>(cost.shape(2))};

  auto inside = [&](int x, int y, int z) {
    return x >= 0 && y >= 0 && z >= 0 && x < shape[0] && y < shape[1] && z < shape[2];
  };
  auto index = [&](int x, int y, int z) { return (std::int64_t(x) * shape[1] + y) * shape[2] + z; };
  auto free = [&](int x, int y, int z) { return grid(x, y, z) > 0.0f; };

  require(inside(start[0], start[1], start[2]) && inside(goal[0], goal[1], goal[2]),
          "start and goal must lie inside the grid");
  if (!free(start[0], start[1], start[2]) || !free(goal[0], goal[1], goal[2])) return {{}, 0};

  auto heuristic = [&](int x, int y, int z) {
    const double dx = x - goal[0], dy = y - goal[1], dz = z - goal[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  };

  const std::int64_t size = std::int64_t(shape[0]) * shape[1] * shape[2];
  std::vector<double> best(size, std::numeric_limits<double>::infinity());
  std::vector<std::int64_t> parent(size, -1);
  std::vector<char> closed(size, 0);

  // Ties are broken by cell index, which keeps the result deterministic.
  using Entry = std::pair<double, std::int64_t>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;

  const std::int64_t source = index(start[0], start[1], start[2]), target = index(goal[0], goal[1], goal[2]);
  best[source] = 0.0;
  open.push({heuristic(start[0], start[1], start[2]), source});
  std::int64_t expanded = 0;

  while (!open.empty()) {
    const std::int64_t current = open.top().second;
    open.pop();
    if (closed[current]) continue;
    closed[current] = 1;
    ++expanded;
    if (current == target) break;

    const int z = static_cast<int>(current % shape[2]);
    const int y = static_cast<int>((current / shape[2]) % shape[1]);
    const int x = static_cast<int>(current / shape[2] / shape[1]);

    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -1; dz <= 1; ++dz) {
          if (!dx && !dy && !dz) continue;
          const int nx = x + dx, ny = y + dy, nz = z + dz;
          if (!inside(nx, ny, nz) || !free(nx, ny, nz)) continue;

          // Forbid squeezing diagonally past a blocked cell.
          if (!free(x + dx, y, z) || !free(x, y + dy, z) || !free(x, y, z + dz)) continue;

          const std::int64_t next = index(nx, ny, nz);
          if (closed[next]) continue;
          const double length = std::sqrt(double(dx * dx + dy * dy + dz * dz));
          const double g = best[current] + length * 0.5 * (grid(x, y, z) + grid(nx, ny, nz));
          if (g < best[next]) {
            best[next] = g;
            parent[next] = current;
            open.push({g + heuristic(nx, ny, nz), next});
          }
        }
  }

  if (!closed[target]) return {{}, expanded};
  std::vector<std::array<int, 3>> path;
  for (std::int64_t at = target; at >= 0; at = parent[at])
    path.push_back({static_cast<int>(at / shape[2] / shape[1]), static_cast<int>((at / shape[2]) % shape[1]),
                    static_cast<int>(at % shape[2])});
  std::reverse(path.begin(), path.end());
  return {path, expanded};
}

}  // namespace

PYBIND11_MODULE(amari_core, m) {
  m.doc() = "Pose refinement, bundle adjustment and A* search for Amari";
  m.def("refine_pose", &refine_pose, py::arg("T_cw"), py::arg("points"), py::arg("pixels"), py::arg("weights"),
        py::arg("K"), py::arg("huber") = 2.0, py::arg("iterations") = 15);
  m.def("bundle_adjust", &bundle_adjust, py::arg("poses"), py::arg("fixed"), py::arg("points"),
        py::arg("camera_index"), py::arg("point_index"), py::arg("pixels"), py::arg("weights"),
        py::arg("prior_depth"), py::arg("prior_scale"), py::arg("K"), py::arg("huber") = 2.0,
        py::arg("iterations") = 10);
  m.def("astar", &astar, py::arg("cost"), py::arg("start"), py::arg("goal"));
}
