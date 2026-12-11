#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using Grid = std::vector<std::vector<double>>;
using Clock = std::chrono::steady_clock;

enum Phase {
    SolverTime, Initialization, BuildSystem, InitialBarrier,
    SolverWorkspace, DeviceInitialization,
    ApplyOperator, ResetDirection, UpdateSolution, Precondition, UpdateDirection,
    DotPartial, DotFinish,
    InputToDevice, HaloToHost, HaloToDevice, DotToHost, SolutionToHost,
    HaloMPI, DotMPI, GatherMPI, SaveSolution,
    PhaseCount
};

using Timings = std::array<double, PhaseCount>;

const char* const phase_names[PhaseCount] = {
    "Time", "Initialization", "Build system", "Initial MPI barrier",
    "CG workspace", "GPU buffer initialization",
    "Apply A", "Reset residual and direction", "Update solution and residual",
    "Apply preconditioner", "Update search direction",
    "Dot partial sums", "Dot final sum",
    "Input host to device", "Halo device to host", "Halo host to device",
    "Dot result device to host", "Solution device to host",
    "MPI halo exchange", "MPI Allreduce", "MPI solution gather", "Save solution"
};

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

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

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << "CUDA: " << cudaGetErrorString(status) << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

struct CudaTimer {
    struct Sample {
        cudaEvent_t start, stop;
        Phase phase;
    };

    Timings& times;
    std::array<Sample, 24> samples;
    std::size_t used = 0;

    explicit CudaTimer(Timings& timings) : times(timings) {
        for (auto& sample : samples) {
            check_cuda(cudaEventCreate(&sample.start));
            check_cuda(cudaEventCreate(&sample.stop));
        }
    }

    ~CudaTimer() {
        for (const auto& sample : samples) {
            check_cuda(cudaEventDestroy(sample.start));
            check_cuda(cudaEventDestroy(sample.stop));
        }
    }

    CudaTimer(const CudaTimer&) = delete;
    CudaTimer& operator=(const CudaTimer&) = delete;

    void start() {
        if (used == samples.size())
            collect();
        check_cuda(cudaEventRecord(samples[used].start));
    }

    void stop(Phase phase) {
        check_cuda(cudaEventRecord(samples[used].stop));
        samples[used].phase = phase;
        ++used;
    }

    void collect() {
        if (used == 0)
            return;

        check_cuda(cudaEventSynchronize(samples[used - 1].stop));
        for (std::size_t i = 0; i < used; ++i) {
            const auto& sample = samples[i];
            float milliseconds;
            check_cuda(cudaEventElapsedTime(&milliseconds, sample.start, sample.stop));
            times[sample.phase] += milliseconds * 1e-3;
        }
        used = 0;
    }
};

struct DeviceGrid {
    double* values;

    explicit DeviceGrid(std::size_t size) {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&values), size * sizeof(double)));
    }

    ~DeviceGrid() {
        check_cuda(cudaFree(values));
    }

    DeviceGrid(const DeviceGrid&) = delete;
    DeviceGrid& operator=(const DeviceGrid&) = delete;
};

constexpr int warp_threads = 32;

struct SolverBuffers {
    int nx, ny;
    dim3 threads, blocks, dot_blocks;
    int dot_partials;
    std::vector<double> host, halo_send, halo_recv;
    DeviceGrid diag, b, w, next_w, r, z, p, Ap;
    DeviceGrid partial_sums, dot_result;
    CudaTimer timer;

    SolverBuffers(const Grid& diag_grid, Timings& times)
        : nx(diag_grid.size() - 2), ny(diag_grid[0].size() - 2),
          threads(warp_threads, 8),
          blocks((std::max(ny, 1) + threads.x - 1) / threads.x,
                 (std::max(nx, 1) + threads.y - 1) / threads.y),
          dot_blocks(std::min(blocks.x, 16u), std::min(blocks.y, 16u)),
          dot_partials(dot_blocks.x * dot_blocks.y * threads.y),
          host(diag_grid.size() * diag_grid[0].size()),
          halo_send(std::max(1, std::max(nx, ny))), halo_recv(halo_send.size()),
          diag(host.size()), b(host.size()), w(host.size()), next_w(host.size()),
          r(host.size()), z(host.size()), p(host.size()), Ap(host.size()),
          partial_sums(dot_partials), dot_result(1), timer(times) {}

    void zero_buffers() {
        const std::size_t bytes = host.size() * sizeof(double);
        timer.start();
        check_cuda(cudaMemset(next_w.values, 0, bytes));
        check_cuda(cudaMemset(p.values, 0, bytes));
        timer.stop(DeviceInitialization);
    }

    void upload(const Grid& grid, double* device) {
        const std::size_t stride = grid[0].size();
        for (std::size_t i = 0; i < grid.size(); ++i)
            std::copy(grid[i].begin(), grid[i].end(), host.begin() + i * stride);
        timer.start();
        check_cuda(cudaMemcpy(device, host.data(), host.size() * sizeof(double),
                              cudaMemcpyHostToDevice));
        timer.stop(InputToDevice);
    }

    void download(const double* device, Grid& grid) {
        if (nx == 0 || ny == 0)
            return;

        const std::size_t stride = grid[0].size();
        const std::size_t width = ny * sizeof(double);
        timer.start();
        check_cuda(cudaMemcpy2D(host.data(), width, device + stride + 1,
                                stride * sizeof(double), width, nx,
                                cudaMemcpyDeviceToHost));
        timer.stop(SolutionToHost);
        for (int i = 0; i < nx; ++i)
            std::copy_n(host.begin() + static_cast<std::size_t>(i) * ny,
                        ny, grid[i + 1].begin() + 1);
    }
};

void exchange_halo(double* device_w, const Domain& d, SolverBuffers& buffers) {
    const int nx = buffers.nx;
    const int ny = buffers.ny;
    const std::size_t stride = static_cast<std::size_t>(ny) + 2;
    const std::size_t pitch = stride * sizeof(double);
    const std::size_t first = stride + 1;
    double* send = buffers.halo_send.data();
    double* recv = buffers.halo_recv.data();

    auto exchange_edge = [&](std::size_t from, std::size_t to, int columns, int rows,
                              int destination, int source, int tag) {
        const std::size_t width = columns * sizeof(double);
        const int count = columns * rows;
        if (count > 0 && destination != MPI_PROC_NULL) {
            buffers.timer.start();
            check_cuda(cudaMemcpy2D(send, width, device_w + from, pitch, width, rows,
                                    cudaMemcpyDeviceToHost));
            buffers.timer.stop(HaloToHost);
        }

        const auto start = Clock::now();
        MPI_Sendrecv(send, count, MPI_DOUBLE, destination, tag,
                     recv, count, MPI_DOUBLE, source, tag, d.comm, MPI_STATUS_IGNORE);
        buffers.timer.times[HaloMPI] += seconds_since(start);

        if (count > 0 && source != MPI_PROC_NULL) {
            buffers.timer.start();
            check_cuda(cudaMemcpy2D(device_w + to, pitch, recv, width, width, rows,
                                    cudaMemcpyHostToDevice));
            buffers.timer.stop(HaloToDevice);
        }
    };

    exchange_edge(first, (nx + 1) * stride + 1, ny, 1, d.left, d.right, 0);
    exchange_edge(nx * stride + 1, 1, ny, 1, d.right, d.left, 1);
    exchange_edge(first, stride + ny + 1, 1, nx, d.down, d.up, 2);
    exchange_edge(stride + ny, stride, 1, nx, d.up, d.down, 3);
}

__device__ std::size_t interior_index(int nx, int ny) {
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > nx || j > ny)
        return 0;
    return static_cast<std::size_t>(i) * (ny + 2) + j;
}

__global__ void apply_A_kernel(const double* w, const double* diag, double* Aw,
                               int nx, int ny, double ax, double ay) {
    const std::size_t k = interior_index(nx, ny);
    if (k == 0)
        return;
    const std::size_t stride = static_cast<std::size_t>(ny) + 2;
    Aw[k] = diag[k] * w[k]
            - ax * (w[k - stride] + w[k + stride])
            - ay * (w[k - 1] + w[k + 1]);
}

__global__ void reset_direction_kernel(const double* b, const double* Ap,
                                        const double* diag, double* r, double* z,
                                        double* p, int nx, int ny) {
    const std::size_t k = interior_index(nx, ny);
    if (k == 0)
        return;
    r[k] = b[k] - Ap[k];
    z[k] = r[k] / diag[k];
    p[k] = z[k];
}

__global__ void update_solution_kernel(const double* w, double* next_w,
                                        double* r, const double* p, const double* Ap,
                                        double alpha, int nx, int ny) {
    const std::size_t k = interior_index(nx, ny);
    if (k == 0)
        return;
    next_w[k] = w[k] + alpha * p[k];
    r[k] -= alpha * Ap[k];
}

__global__ void precondition_kernel(const double* r, const double* diag, double* z,
                                     int nx, int ny) {
    const std::size_t k = interior_index(nx, ny);
    if (k != 0)
        z[k] = r[k] / diag[k];
}

__global__ void update_direction_kernel(double* p, const double* z, double beta,
                                         int nx, int ny) {
    const std::size_t k = interior_index(nx, ny);
    if (k != 0)
        p[k] = z[k] + beta * p[k];
}

void apply_A(double* device_w, const Domain& d, double h1, double h2,
             SolverBuffers& buffers) {
    exchange_halo(device_w, d, buffers);
    const double ax = 1.0 / (h1 * h1);
    const double ay = 1.0 / (h2 * h2);
    buffers.timer.start();
    apply_A_kernel<<<buffers.blocks, buffers.threads>>>(
        device_w, buffers.diag.values, buffers.Ap.values, buffers.nx, buffers.ny, ax, ay);
    check_cuda(cudaGetLastError());
    buffers.timer.stop(ApplyOperator);
}

__device__ double warp_sum(double sum) {
    for (int offset = warp_threads / 2; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    return sum;
}

__global__ void dot_partial_kernel(const double* a, const double* b, double* partials,
                                    int nx, int ny) {
    const int first_i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int first_j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int step_i = gridDim.y * blockDim.y;
    const int step_j = gridDim.x * blockDim.x;
    const std::size_t stride = static_cast<std::size_t>(ny) + 2;
    double sum = 0.0;
    for (int i = first_i; i <= nx; i += step_i) {
        for (int j = first_j; j <= ny; j += step_j) {
            const std::size_t k = i * stride + j;
            sum += a[k] * b[k];
        }
    }

    sum = warp_sum(sum);
    if (threadIdx.x == 0) {
        const int block = blockIdx.y * gridDim.x + blockIdx.x;
        partials[block * blockDim.y + threadIdx.y] = sum;
    }
}

__global__ void dot_finish_kernel(const double* partials, double* result, int count) {
    double sum = 0.0;
    for (int i = threadIdx.x; i < count; i += warp_threads)
        sum += partials[i];

    sum = warp_sum(sum);
    if (threadIdx.x == 0)
        *result = sum;
}

double dot(const double* a, const double* b, const Domain& d,
           double h1, double h2, SolverBuffers& buffers) {
    buffers.timer.start();
    dot_partial_kernel<<<buffers.dot_blocks, buffers.threads>>>(
        a, b, buffers.partial_sums.values, buffers.nx, buffers.ny);
    check_cuda(cudaGetLastError());
    buffers.timer.stop(DotPartial);

    buffers.timer.start();
    dot_finish_kernel<<<1, warp_threads>>>(
        buffers.partial_sums.values, buffers.dot_result.values, buffers.dot_partials);
    check_cuda(cudaGetLastError());
    buffers.timer.stop(DotFinish);

    double local;
    buffers.timer.start();
    check_cuda(cudaMemcpy(&local, buffers.dot_result.values, sizeof(double),
                          cudaMemcpyDeviceToHost));
    buffers.timer.stop(DotToHost);
    buffers.timer.collect();

    double result;
    const auto start = Clock::now();
    MPI_Allreduce(&local, &result, 1, MPI_DOUBLE, MPI_SUM, d.comm);
    buffers.timer.times[DotMPI] += seconds_since(start);
    return h1 * h2 * result;
}

double norm(const double* a, const Domain& d, double h1, double h2, SolverBuffers& buffers) {
    return std::sqrt(dot(a, a, d, h1, h2, buffers));
}

int solve_cg(Grid& w, const Grid& diag, const Grid& b,
             const Domain& d, double h1, double h2, double delta, Timings& times,
             int iteration_limit) {
    int nx = w.size() - 2;
    int ny = w[0].size() - 2;
    const long long unknowns = 1LL * (d.M - 1) * (d.N - 1);
    const int limit = iteration_limit > 0 ? iteration_limit : std::numeric_limits<int>::max();
    const int max_iter = static_cast<int>(std::min<long long>(unknowns, limit));
    const bool report_memory = iteration_limit > 0;
    const std::size_t mib = 1024 * 1024;
    std::size_t free_before = 0, total = 0;
    if (report_memory) {
        int device;
        cudaDeviceProp properties;
        char pci_bus_id[32];
        check_cuda(cudaGetDevice(&device));
        check_cuda(cudaGetDeviceProperties(&properties, device));
        check_cuda(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device));
        check_cuda(cudaMemGetInfo(&free_before, &total));
        std::cout << "GPU device, rank " << d.rank << ": " << properties.name
                  << ", PCI " << pci_bus_id << ", total " << total / mib
                  << " MiB, free before solver buffers "
                  << free_before / mib << " MiB" << std::endl;
    }

    const auto workspace_start = Clock::now();
    SolverBuffers buffers(diag, times);
    times[SolverWorkspace] = seconds_since(workspace_start);
    double* device_w = buffers.w.values;
    double* device_next_w = buffers.next_w.values;
    buffers.upload(diag, buffers.diag.values);
    buffers.upload(b, buffers.b.values);
    buffers.zero_buffers();
    buffers.upload(w, device_w);

    auto reset_direction = [&] {
        apply_A(device_w, d, h1, h2, buffers);
        buffers.timer.start();
        reset_direction_kernel<<<buffers.blocks, buffers.threads>>>(
            buffers.b.values, buffers.Ap.values, buffers.diag.values,
            buffers.r.values, buffers.z.values, buffers.p.values, nx, ny);
        check_cuda(cudaGetLastError());
        buffers.timer.stop(ResetDirection);
    };

    reset_direction();
    double rz = dot(buffers.r.values, buffers.z.values, d, h1, h2, buffers);
    double bw = dot(buffers.b.values, device_w, d, h1, h2, buffers);
    double rw = dot(buffers.r.values, device_w, d, h1, h2, buffers);
    double J = -0.5 * (bw + rw);

    int iterations = 0;
    while (iterations < max_iter && rz > 0.0) {
        ++iterations;
        apply_A(buffers.p.values, d, h1, h2, buffers);
        double alpha = rz / dot(buffers.Ap.values, buffers.p.values, d, h1, h2, buffers);

        buffers.timer.start();
        update_solution_kernel<<<buffers.blocks, buffers.threads>>>(
            device_w, device_next_w, buffers.r.values, buffers.p.values,
            buffers.Ap.values, alpha, nx, ny);
        check_cuda(cudaGetLastError());
        buffers.timer.stop(UpdateSolution);
        bw = dot(buffers.b.values, device_next_w, d, h1, h2, buffers);
        rw = dot(buffers.r.values, device_next_w, d, h1, h2, buffers);
        double next_J = -0.5 * (bw + rw);

        if (next_J > J + 1e-12 * std::abs(J)) {
            reset_direction();
            rz = dot(buffers.r.values, buffers.z.values, d, h1, h2, buffers);
            bw = dot(buffers.b.values, device_w, d, h1, h2, buffers);
            rw = dot(buffers.r.values, device_w, d, h1, h2, buffers);
            J = -0.5 * (bw + rw);
            continue;
        }

        std::swap(device_w, device_next_w);
        J = next_J;
        if (std::abs(alpha) * norm(buffers.p.values, d, h1, h2, buffers) < delta)
            break;

        buffers.timer.start();
        precondition_kernel<<<buffers.blocks, buffers.threads>>>(
            buffers.r.values, buffers.diag.values, buffers.z.values, nx, ny);
        check_cuda(cudaGetLastError());
        buffers.timer.stop(Precondition);

        double next_rz = dot(buffers.r.values, buffers.z.values, d, h1, h2, buffers);
        double beta = next_rz / rz;
        buffers.timer.start();
        update_direction_kernel<<<buffers.blocks, buffers.threads>>>(
            buffers.p.values, buffers.z.values, beta, nx, ny);
        check_cuda(cudaGetLastError());
        buffers.timer.stop(UpdateDirection);
        rz = next_rz;
    }
    buffers.download(device_w, w);
    buffers.timer.collect();
    if (report_memory) {
        std::size_t free_now;
        check_cuda(cudaMemGetInfo(&free_now, &total));
        std::cout << "GPU memory, rank " << d.rank << ": used "
                  << (total - free_now) / mib << " of " << total / mib
                  << " MiB, free " << free_now / mib << " MiB" << std::endl;
    }
    return iterations;
}

void save_solution(const Grid& w, const Domain& d, double h1, double h2, Timings& times) {
    const auto save_start = Clock::now();
    int P;
    MPI_Comm_size(d.comm, &P);
    int nx = w.size() - 2;
    int ny = w[0].size() - 2;
    int range[4] = {d.ib, d.ie, d.jb, d.je};
    std::vector<int> ranges(4 * P), counts(P), offsets(P);
    auto gather_start = Clock::now();
    MPI_Gather(range, 4, MPI_INT, ranges.data(), 4, MPI_INT, 0, d.comm);
    double gather_seconds = seconds_since(gather_start);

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
    gather_start = Clock::now();
    MPI_Gatherv(local.data(), nx * ny, MPI_DOUBLE, values.data(),
                counts.data(), offsets.data(), MPI_DOUBLE, 0, d.comm);
    gather_seconds += seconds_since(gather_start);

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
    times[GatherMPI] += gather_seconds;
    times[SaveSolution] += seconds_since(save_start) - gather_seconds;
}

void select_gpu() {
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0,
                        MPI_INFO_NULL, &local);
    int local_rank;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_free(&local);

    int devices = 0;
    cudaError_t status = cudaGetDeviceCount(&devices);
    if (status == cudaSuccess && devices > 0)
        status = cudaSetDevice(local_rank % devices);

    if (status != cudaSuccess || devices == 0) {
        std::cerr << "CUDA device selection failed: "
                  << (status == cudaSuccess ? "no CUDA devices" : cudaGetErrorString(status))
                  << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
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
    MPI_Init(&argc, &argv);
    select_gpu();

    Timings local{}, maximum{};
    int rank, processes, iterations;
    Clock::time_point finalize_start;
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
        local[Initialization] = seconds_since(start);

        const auto build_start = Clock::now();
        build_system(diag, b, domain, h1, h2, eps);
        local[BuildSystem] = seconds_since(build_start);

        const auto barrier_start = Clock::now();
        MPI_Barrier(domain.comm);
        local[InitialBarrier] = seconds_since(barrier_start);

        const auto solve_start = Clock::now();
        iterations = solve_cg(w, diag, b, domain, h1, h2, delta, local, iteration_limit);
        local[SolverTime] = seconds_since(solve_start);
        if (argc != 5)
            save_solution(w, domain, h1, h2, local);

        MPI_Reduce(local.data(), maximum.data(), PhaseCount, MPI_DOUBLE,
                   MPI_MAX, 0, domain.comm);
        finalize_start = Clock::now();
        MPI_Comm_free(&domain.comm);
    }

    MPI_Finalize();
    const auto finish = Clock::now();
    if (rank == 0) {
        std::cout << std::fixed << std::setprecision(9)
                  << "Processes: " << processes << '\n'
                  << "Iterations: " << iterations << '\n'
                  << phase_names[SolverTime] << ": " << maximum[SolverTime] << " s\n"
                  << "Total time: " << std::chrono::duration<double>(finish - start).count()
                  << " s\n";
        for (int phase = Initialization; phase < PhaseCount; ++phase)
            std::cout << phase_names[phase] << ": " << maximum[phase] << " s\n";
        std::cout << "Finalization: "
                  << std::chrono::duration<double>(finish - finalize_start).count() << " s\n";
    }
    return 0;
}
