ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc

TARGET = parallel_mpi_cuda_$(ARCH)

.PHONY: all clean

all: $(TARGET)

$(TARGET): main_mpi_cuda.cu Makefile
	$(NVCC) -std=c++11 -O2 -arch=$(ARCH) -ccbin="$(HOST_COMP)" \
	    -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1 $< -o $@ -lstdc++ -lm

clean:
	rm -f parallel_mpi_cuda_sm_35 parallel_mpi_cuda_sm_60
