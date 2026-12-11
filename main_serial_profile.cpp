#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Grid = std::vector<std::vector<double>>;
using Clock = std::chrono::steady_clock;

struct SolverTimes {
    double workspace = 0.0;
    double apply_a = 0.0;
    double dot = 0.0;
    double initial_residual = 0.0;
    double update_solution = 0.0;
    double restart_residual = 0.0;
    double precondition = 0.0;
    double update_direction = 0.0;
    double iteration_loop = 0.0;
};

double seconds_between(Clock::time_point start, Clock::time_point finish) {
    return std::chrono::duration<double>(finish - start).count();
}

const double A1 = -1.0, B1 = 4.0;
const double A2 = -1.0, B2 = 4.0;

struct Point {
    double x, y;
};

double v0(double x, double y) {
    return std::sin(x + y);
}

std::vector<Point> clip(const std::vector<Point>& polygon,
                        double a, double b, double c) {
    std::vector<Point> result;
    for (std::size_t k = 0; k < polygon.size(); ++k) {
        Point p = polygon[k];
        Point q = polygon[(k + 1) % polygon.size()];
        double fp = a * p.x + b * p.y - c;
        double fq = a * q.x + b * q.y - c;

        if (fp <= 0.0)
            result.push_back(p);
        if ((fp <= 0.0) != (fq <= 0.0)) {
            double t = fp / (fp - fq);
            result.push_back({p.x + t * (q.x - p.x),
                              p.y + t * (q.y - p.y)});
        }
    }
    return result;
}

double cell_fraction(double x, double y, double h1, double h2) {
    const double x_min = x - h1 / 2;
    const double x_max = x + h1 / 2;
    const double y_min = y - h2 / 2;
    const double y_max = y + h2 / 2;

    constexpr double boundary_roundoff = 1e-14;
    if (y_max < -boundary_roundoff || x_min > 3.0 + boundary_roundoff ||
        x_min + 2.0 * y_min > 7.0 + boundary_roundoff ||
        y_min > 3.0 * x_max + boundary_roundoff)
        return 0.0;

    if (y_min >= -boundary_roundoff && x_max <= 3.0 + boundary_roundoff &&
        x_max + 2.0 * y_max <= 7.0 + boundary_roundoff &&
        y_max <= 3.0 * x_min + boundary_roundoff)
        return 1.0;

    std::vector<Point> polygon = {
        {x_min, y_min}, {x_max, y_min}, {x_max, y_max}, {x_min, y_max}
    };
    polygon = clip(polygon, 0, -1, 0);  // y >= 0
    polygon = clip(polygon, 1, 0, 3);   // x <= 3
    polygon = clip(polygon, 1, 2, 7);   // x + 2y <= 7
    polygon = clip(polygon, -3, 1, 0);  // y <= 3x

    double S = 0.0;
    for (std::size_t k = 1; k + 1 < polygon.size(); ++k) {
        S += (polygon[k].x - polygon[0].x)
             * (polygon[k + 1].y - polygon[0].y)
           - (polygon[k].y - polygon[0].y)
             * (polygon[k + 1].x - polygon[0].x);
    }
    S = std::abs(S) / 2.0;
    return std::max(0.0, std::min(1.0, S / (h1 * h2)));
}

void build_system(Grid& diag, Grid& b, double h1, double h2, double eps) {
    int M = diag.size() - 1;
    int N = diag[0].size() - 1;
    double ax = 1.0 / (h1 * h1);
    double ay = 1.0 / (h2 * h2);

    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            double x = A1 + i * h1;
            double y = A2 + j * h2;
            double theta = cell_fraction(x, y, h1, h2);
            double q = (1.0 - theta) / (eps * eps);

            diag[i][j] = 2.0 * ax + 2.0 * ay + q;
            b[i][j] = theta + q * v0(x, y);

            if (i == 1) b[i][j] += ax * v0(A1, y);
            if (i == M - 1) b[i][j] += ax * v0(B1, y);
            if (j == 1) b[i][j] += ay * v0(x, A2);
            if (j == N - 1) b[i][j] += ay * v0(x, B2);
        }
    }
}

void set_boundary(Grid& w, double h1, double h2) {
    int M = w.size() - 1;
    int N = w[0].size() - 1;
    for (int i = 0; i <= M; ++i) {
        double x = A1 + i * h1;
        w[i][0] = v0(x, A2);
        w[i][N] = v0(x, B2);
    }
    for (int j = 0; j <= N; ++j) {
        double y = A2 + j * h2;
        w[0][j] = v0(A1, y);
        w[M][j] = v0(B1, y);
    }
}

void apply_A(const Grid& w, const Grid& diag, Grid& Aw,
             double h1, double h2, double& seconds) {
    const auto start = Clock::now();
    int M = w.size() - 1;
    int N = w[0].size() - 1;
    double ax = 1.0 / (h1 * h1);
    double ay = 1.0 / (h2 * h2);

    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            Aw[i][j] = diag[i][j] * w[i][j];
            if (i > 1) Aw[i][j] -= ax * w[i - 1][j];
            if (i < M - 1) Aw[i][j] -= ax * w[i + 1][j];
            if (j > 1) Aw[i][j] -= ay * w[i][j - 1];
            if (j < N - 1) Aw[i][j] -= ay * w[i][j + 1];
        }
    }
    seconds += seconds_between(start, Clock::now());
}

double dot(const Grid& a, const Grid& b, double h1, double h2, double& seconds) {
    const auto start = Clock::now();
    int M = a.size() - 1;
    int N = a[0].size() - 1;
    double result = 0.0;
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j)
            result += a[i][j] * b[i][j];
    seconds += seconds_between(start, Clock::now());
    return h1 * h2 * result;
}

double norm(const Grid& a, double h1, double h2, double& dot_seconds) {
    return std::sqrt(dot(a, a, h1, h2, dot_seconds));
}

int solve_cg(Grid& w, const Grid& diag, const Grid& b,
             double h1, double h2, double delta, SolverTimes& times,
             int iteration_limit = 0) {
    int M = w.size() - 1;
    int N = w[0].size() - 1;
    int max_iter = iteration_limit > 0 ? iteration_limit : (M - 1) * (N - 1);

    const auto workspace_start = Clock::now();
    Grid r(M + 1, std::vector<double>(N + 1, 0.0));
    Grid z = r;
    Grid p = r;
    Grid Ap = r;
    Grid next_w = w;
    times.workspace = seconds_between(workspace_start, Clock::now());

    apply_A(w, diag, Ap, h1, h2, times.apply_a);
    auto loop_start = Clock::now();
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            r[i][j] = b[i][j] - Ap[i][j];
            z[i][j] = r[i][j] / diag[i][j];
            p[i][j] = z[i][j];
        }
    }
    times.initial_residual = seconds_between(loop_start, Clock::now());
    double rz = dot(r, z, h1, h2, times.dot);
    double J = -0.5 * (dot(b, w, h1, h2, times.dot)
                       + dot(r, w, h1, h2, times.dot));

    const auto iterations_start = Clock::now();
    int iterations = 0;
    while (iterations < max_iter && rz > 0.0) {
        ++iterations;
        apply_A(p, diag, Ap, h1, h2, times.apply_a);
        double alpha = rz / dot(Ap, p, h1, h2, times.dot);

        loop_start = Clock::now();
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j < N; ++j) {
                next_w[i][j] = w[i][j] + alpha * p[i][j];
                r[i][j] -= alpha * Ap[i][j];
            }
        }
        times.update_solution += seconds_between(loop_start, Clock::now());
        double next_J = -0.5 * (dot(b, next_w, h1, h2, times.dot)
                               + dot(r, next_w, h1, h2, times.dot));

        if (next_J > J + 1e-12 * std::abs(J)) {
            apply_A(w, diag, Ap, h1, h2, times.apply_a);
            loop_start = Clock::now();
            for (int i = 1; i < M; ++i) {
                for (int j = 1; j < N; ++j) {
                    r[i][j] = b[i][j] - Ap[i][j];
                    z[i][j] = r[i][j] / diag[i][j];
                    p[i][j] = z[i][j];
                }
            }
            times.restart_residual += seconds_between(loop_start, Clock::now());
            rz = dot(r, z, h1, h2, times.dot);
            J = -0.5 * (dot(b, w, h1, h2, times.dot)
                       + dot(r, w, h1, h2, times.dot));
            continue;
        }

        w.swap(next_w);
        J = next_J;
        if (std::abs(alpha) * norm(p, h1, h2, times.dot) < delta)
            break;

        loop_start = Clock::now();
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j)
                z[i][j] = r[i][j] / diag[i][j];
        times.precondition += seconds_between(loop_start, Clock::now());

        double next_rz = dot(r, z, h1, h2, times.dot);
        double beta = next_rz / rz;
        loop_start = Clock::now();
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j)
                p[i][j] = z[i][j] + beta * p[i][j];
        times.update_direction += seconds_between(loop_start, Clock::now());
        rz = next_rz;
    }
    times.iteration_loop = seconds_between(iterations_start, Clock::now());
    return iterations;
}

void save_solution(const Grid& w, double h1, double h2) {
    int M = w.size() - 1;
    int N = w[0].size() - 1;
    std::ofstream file("solution.dat");
    file << std::setprecision(17);

    for (int i = 0; i <= M; ++i) {
        double x = A1 + i * h1;
        for (int j = 0; j <= N; ++j) {
            double y = A2 + j * h2;
            file << x << ' ' << y << ' ' << w[i][j] << '\n';
        }
        file << '\n';
    }
}

int main(int argc, char* argv[]) {
    const int iteration_limit = argc >= 4 ? std::atoi(argv[3]) : 0;
    if (argc < 3 || argc > 5 || (argc >= 4 && iteration_limit <= 0) ||
        (argc == 5 && std::string(argv[4]) != "--no-save")) {
        std::cerr << "Usage: " << argv[0] << " M N [max_iter [--no-save]]\n";
        return 1;
    }

    const auto start = Clock::now();
    Clock::time_point system_start, boundary_start, solve_start, save_start, cleanup_start;
    SolverTimes times;
    int iterations;
    {
        int M = std::atoi(argv[1]);
        int N = std::atoi(argv[2]);

        const double h1 = (B1 - A1) / M;
        const double h2 = (B2 - A2) / N;
        const double h = std::max(h1, h2);
        const double eps = h * h;
        const double delta = 1e-6;

        Grid diag(M + 1, std::vector<double>(N + 1, 0.0));
        Grid b = diag;
        Grid w = diag;

        system_start = Clock::now();
        build_system(diag, b, h1, h2, eps);
        boundary_start = Clock::now();
        set_boundary(w, h1, h2);
        solve_start = Clock::now();
        iterations = solve_cg(w, diag, b, h1, h2, delta, times, iteration_limit);
        save_start = Clock::now();
        if (argc != 5)
            save_solution(w, h1, h2);
        cleanup_start = Clock::now();
    }
    const auto finish = Clock::now();

    std::cout << std::fixed << std::setprecision(9)
              << "Iterations: " << iterations << '\n'
              << "Time: " << seconds_between(solve_start, save_start) << " s\n"
              << "Total time: " << seconds_between(start, finish) << " s\n"
              << "Iteration loop: " << times.iteration_loop << " s\n"
              << "Initialization: " << seconds_between(start, system_start) << " s\n"
              << "Build system: " << seconds_between(system_start, boundary_start) << " s\n"
              << "Boundary conditions: " << seconds_between(boundary_start, solve_start) << " s\n"
              << "CG workspace: " << times.workspace << " s\n"
              << "Apply A: " << times.apply_a << " s\n"
              << "Dot products: " << times.dot << " s\n"
              << "Initial residual and direction: " << times.initial_residual << " s\n"
              << "Update solution and residual: " << times.update_solution << " s\n"
              << "Restart residual and direction: " << times.restart_residual << " s\n"
              << "Apply preconditioner: " << times.precondition << " s\n"
              << "Update search direction: " << times.update_direction << " s\n"
              << "Save solution: " << seconds_between(save_start, cleanup_start) << " s\n"
              << "Finalization: " << seconds_between(cleanup_start, finish) << " s\n";
    return 0;
}
