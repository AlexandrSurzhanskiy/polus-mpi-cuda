#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using Grid = std::vector<std::vector<double>>;
using Clock = std::chrono::steady_clock;

const double A1 = -1.0, B1 = 4.0;
const double A2 = -1.0, B2 = 4.0;

struct Point {
    double x, y;
};

struct Domain {
    MPI_Comm comm;
    int M, N;
    int rank;
    int Px, Py;
    int a, b;
    int i0, i1, j0, j1;
    int ib, ie, jb, je;
    int left, right, down, up;
};

void choose_process_grid(int M, int N, int P, int& Px, int& Py) {
    Px = Py = 0;
    double best_R = 3.0;

    for (int px = 1; px <= P; ++px) {
        if (P % px != 0)
            continue;
        int py = P / px;
        if (px > M || py > N)
            continue;

        double nx_min = M / px + 1;
        double nx_max = (M + px - 1) / px + 1;
        double ny_min = N / py + 1;
        double ny_max = (N + py - 1) / py + 1;
        double R = std::max(nx_max / ny_min, ny_max / nx_min);

        if (R <= 2.0 && R < best_R) {
            best_R = R;
            Px = px;
            Py = py;
        }
    }
}

Domain make_domain(int M, int N) {
    Domain d;
    d.M = M;
    d.N = N;
    int P;
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    choose_process_grid(M, N, P, d.Px, d.Py);
    if (d.Px == 0)
        MPI_Abort(MPI_COMM_WORLD, 1);

    int dims[2] = {d.Px, d.Py};
    int periods[2] = {0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &d.comm);
    MPI_Comm_rank(d.comm, &d.rank);

    int coords[2];
    MPI_Cart_coords(d.comm, d.rank, 2, coords);
    d.a = coords[0];
    d.b = coords[1];

    d.i0 = d.a * M / d.Px;
    d.i1 = (d.a + 1) * M / d.Px;
    d.j0 = d.b * N / d.Py;
    d.j1 = (d.b + 1) * N / d.Py;

    d.ib = d.i0 + 1;
    d.ie = std::min(d.i1, M - 1);
    d.jb = d.j0 + 1;
    d.je = std::min(d.j1, N - 1);

    MPI_Cart_shift(d.comm, 0, 1, &d.left, &d.right);
    MPI_Cart_shift(d.comm, 1, 1, &d.down, &d.up);
    return d;
}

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
    polygon = clip(polygon, 0, -1, 0);
    polygon = clip(polygon, 1, 0, 3);
    polygon = clip(polygon, 1, 2, 7);
    polygon = clip(polygon, -3, 1, 0);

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

void build_system(Grid& diag, Grid& b, const Domain& d,
                  double h1, double h2, double eps) {
    int nx = diag.size() - 2;
    int ny = diag[0].size() - 2;
    double ax = 1.0 / (h1 * h1);
    double ay = 1.0 / (h2 * h2);

#pragma omp parallel for schedule(static)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            int gi = d.ib + i - 1;
            int gj = d.jb + j - 1;
            double x = A1 + gi * h1;
            double y = A2 + gj * h2;
            double theta = cell_fraction(x, y, h1, h2);
            double q = (1.0 - theta) / (eps * eps);

            diag[i][j] = 2.0 * ax + 2.0 * ay + q;
            b[i][j] = theta + q * v0(x, y);

            if (gi == 1) b[i][j] += ax * v0(A1, y);
            if (gi == d.M - 1) b[i][j] += ax * v0(B1, y);
            if (gj == 1) b[i][j] += ay * v0(x, A2);
            if (gj == d.N - 1) b[i][j] += ay * v0(x, B2);
        }
    }
}

void exchange(Grid& w, const Domain& d) {
    int nx = w.size() - 2;
    int ny = w[0].size() - 2;

    MPI_Sendrecv(w[1].data() + 1, ny, MPI_DOUBLE, d.left, 0,
                 w[nx + 1].data() + 1, ny, MPI_DOUBLE, d.right, 0,
                 d.comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(w[nx].data() + 1, ny, MPI_DOUBLE, d.right, 1,
                 w[0].data() + 1, ny, MPI_DOUBLE, d.left, 1,
                 d.comm, MPI_STATUS_IGNORE);

    std::vector<double> send(nx), recv(nx);
    for (int i = 1; i <= nx; ++i)
        send[i - 1] = w[i][1];
    MPI_Sendrecv(send.data(), nx, MPI_DOUBLE, d.down, 2,
                 recv.data(), nx, MPI_DOUBLE, d.up, 2,
                 d.comm, MPI_STATUS_IGNORE);
    if (d.up != MPI_PROC_NULL)
        for (int i = 1; i <= nx; ++i)
            w[i][ny + 1] = recv[i - 1];

    for (int i = 1; i <= nx; ++i)
        send[i - 1] = w[i][ny];
    MPI_Sendrecv(send.data(), nx, MPI_DOUBLE, d.up, 3,
                 recv.data(), nx, MPI_DOUBLE, d.down, 3,
                 d.comm, MPI_STATUS_IGNORE);
    if (d.down != MPI_PROC_NULL)
        for (int i = 1; i <= nx; ++i)
            w[i][0] = recv[i - 1];
}

void apply_A(Grid& w, const Grid& diag, Grid& Aw, const Domain& d,
             double h1, double h2) {
    int nx = w.size() - 2;
    int ny = w[0].size() - 2;
    double ax = 1.0 / (h1 * h1);
    double ay = 1.0 / (h2 * h2);
    exchange(w, d);

#pragma omp parallel for schedule(static)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            Aw[i][j] = diag[i][j] * w[i][j]
                      - ax * (w[i - 1][j] + w[i + 1][j])
                      - ay * (w[i][j - 1] + w[i][j + 1]);
        }
    }
}

double dot(const Grid& a, const Grid& b, const Domain& d,
           double h1, double h2) {
    int nx = a.size() - 2;
    int ny = a[0].size() - 2;
    double local = 0.0;
#pragma omp parallel for schedule(static) reduction(+:local)
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j)
            local += a[i][j] * b[i][j];
    double result;
    MPI_Allreduce(&local, &result, 1, MPI_DOUBLE, MPI_SUM, d.comm);
    return h1 * h2 * result;
}

double norm(const Grid& a, const Domain& d, double h1, double h2) {
    return std::sqrt(dot(a, a, d, h1, h2));
}

int solve_cg(Grid& w, const Grid& diag, const Grid& b,
             const Domain& d, double h1, double h2, double delta, int iteration_limit) {
    int nx = w.size() - 2;
    int ny = w[0].size() - 2;
    const long long unknowns = 1LL * (d.M - 1) * (d.N - 1);
    const int limit = iteration_limit > 0 ? iteration_limit : std::numeric_limits<int>::max();
    const int max_iter = static_cast<int>(std::min<long long>(unknowns, limit));

    Grid r(nx + 2, std::vector<double>(ny + 2, 0.0));
    Grid z = r;
    Grid p = r;
    Grid Ap = r;
    Grid next_w = w;

    apply_A(w, diag, Ap, d, h1, h2);
#pragma omp parallel for schedule(static)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            r[i][j] = b[i][j] - Ap[i][j];
            z[i][j] = r[i][j] / diag[i][j];
            p[i][j] = z[i][j];
        }
    }
    double rz = dot(r, z, d, h1, h2);
    double bw = dot(b, w, d, h1, h2);
    double rw = dot(r, w, d, h1, h2);
    double J = -0.5 * (bw + rw);

    int iterations = 0;
    while (iterations < max_iter && rz > 0.0) {
        ++iterations;
        apply_A(p, diag, Ap, d, h1, h2);
        double alpha = rz / dot(Ap, p, d, h1, h2);

#pragma omp parallel for schedule(static)
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                next_w[i][j] = w[i][j] + alpha * p[i][j];
                r[i][j] -= alpha * Ap[i][j];
            }
        }
        bw = dot(b, next_w, d, h1, h2);
        rw = dot(r, next_w, d, h1, h2);
        double next_J = -0.5 * (bw + rw);

        if (next_J > J + 1e-12 * std::abs(J)) {
            apply_A(w, diag, Ap, d, h1, h2);
#pragma omp parallel for schedule(static)
            for (int i = 1; i <= nx; ++i) {
                for (int j = 1; j <= ny; ++j) {
                    r[i][j] = b[i][j] - Ap[i][j];
                    z[i][j] = r[i][j] / diag[i][j];
                    p[i][j] = z[i][j];
                }
            }
            rz = dot(r, z, d, h1, h2);
            bw = dot(b, w, d, h1, h2);
            rw = dot(r, w, d, h1, h2);
            J = -0.5 * (bw + rw);
            continue;
        }

        w.swap(next_w);
        J = next_J;
        if (std::abs(alpha) * norm(p, d, h1, h2) < delta)
            break;

#pragma omp parallel for schedule(static)
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j)
                z[i][j] = r[i][j] / diag[i][j];

        double next_rz = dot(r, z, d, h1, h2);
        double beta = next_rz / rz;
#pragma omp parallel for schedule(static)
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j)
                p[i][j] = z[i][j] + beta * p[i][j];
        rz = next_rz;
    }
    return iterations;
}

void save_solution(const Grid& w, const Domain& d, double h1, double h2) {
    int P;
    MPI_Comm_size(d.comm, &P);
    int nx = w.size() - 2;
    int ny = w[0].size() - 2;
    int range[4] = {d.ib, d.ie, d.jb, d.je};
    std::vector<int> ranges(4 * P), counts(P), offsets(P);
    MPI_Gather(range, 4, MPI_INT, ranges.data(), 4, MPI_INT, 0, d.comm);

    std::vector<double> local(nx * ny), values;
    int k = 0;
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j)
            local[k++] = w[i][j];

    if (d.rank == 0) {
        int total = 0;
        for (int r = 0; r < P; ++r) {
            counts[r] = (ranges[4 * r + 1] - ranges[4 * r] + 1)
                        * (ranges[4 * r + 3] - ranges[4 * r + 2] + 1);
            offsets[r] = total;
            total += counts[r];
        }
        values.resize(total);
    }
    MPI_Gatherv(local.data(), nx * ny, MPI_DOUBLE, values.data(),
                counts.data(), offsets.data(), MPI_DOUBLE, 0, d.comm);

    if (d.rank == 0) {
        Grid solution(d.M + 1, std::vector<double>(d.N + 1, 0.0));
        for (int r = 0; r < P; ++r) {
            k = offsets[r];
            for (int i = ranges[4 * r]; i <= ranges[4 * r + 1]; ++i)
                for (int j = ranges[4 * r + 2]; j <= ranges[4 * r + 3]; ++j)
                    solution[i][j] = values[k++];
        }

        std::ofstream file("solution.dat");
        file << std::setprecision(17);
        for (int i = 0; i <= d.M; ++i) {
            double x = A1 + i * h1;
            for (int j = 0; j <= d.N; ++j) {
                double y = A2 + j * h2;
                double value = solution[i][j];
                if (i == 0 || i == d.M || j == 0 || j == d.N)
                    value = v0(x, y);
                file << x << ' ' << y << ' ' << value << '\n';
            }
            file << '\n';
        }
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
    int thread_support;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &thread_support);
    if (thread_support < MPI_THREAD_FUNNELED)
        MPI_Abort(MPI_COMM_WORLD, 1);

    int rank, processes, iterations, threads;
    double maximum[2] = {};
    {
        int M = std::atoi(argv[1]);
        int N = std::atoi(argv[2]);
        Domain domain = make_domain(M, N);
        rank = domain.rank;
        MPI_Comm_size(domain.comm, &processes);

        const double h1 = (B1 - A1) / M;
        const double h2 = (B2 - A2) / N;
        const double h = std::max(h1, h2);
        const double eps = h * h;
        const double delta = 1e-6;
        int nx = domain.ie - domain.ib + 1;
        int ny = domain.je - domain.jb + 1;

        Grid diag(nx + 2, std::vector<double>(ny + 2, 0.0));
        Grid b = diag;
        Grid w = diag;
        const double build_start = MPI_Wtime();
        build_system(diag, b, domain, h1, h2, eps);
        const double build_seconds = MPI_Wtime() - build_start;

        MPI_Barrier(domain.comm);
        const double solve_start = MPI_Wtime();
        iterations = solve_cg(w, diag, b, domain, h1, h2, delta, iteration_limit);
        double local[2] = {MPI_Wtime() - solve_start, build_seconds};
        MPI_Reduce(local, maximum, 2, MPI_DOUBLE, MPI_MAX, 0, domain.comm);

        if (rank == 0) {
#pragma omp parallel
            {
#pragma omp single
                threads = omp_get_num_threads();
            }
        }
        if (argc != 5)
            save_solution(w, domain, h1, h2);
        MPI_Comm_free(&domain.comm);
    }
    MPI_Finalize();
    const double total = std::chrono::duration<double>(Clock::now() - start).count();
    if (rank == 0) {
        std::cout << std::fixed << std::setprecision(9);
        std::cout << "Processes: " << processes << '\n';
        std::cout << "Threads: " << threads << '\n';
        std::cout << "Iterations: " << iterations << '\n';
        std::cout << "Time: " << maximum[0] << " s\n";
        std::cout << "Total time: " << total << " s\n";
        std::cout << "Build system: " << maximum[1] << " s\n";
    }
    return 0;
}
