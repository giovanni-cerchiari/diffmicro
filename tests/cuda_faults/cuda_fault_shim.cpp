// LD_PRELOAD fault-injection library for the test cli_cuda_faults (tests/cuda_faults/cli_cuda_faults.cmake), Linux only.
// It replaces some functions of the shared CUDA runtime and cuFFT libraries (looked up with dlsym(RTLD_NEXT)) and makes
// the chosen call fail, to check that diffmicro ends with code 2 and "@done status=error" and removes its temporary files.
// Environment (all optional; counters are 1-based and count every call of that function in the process):
//   CAP_BYTES=n        cudaMalloc of more than n bytes fails (cudaErrorMemoryAllocation)
//   FAIL_MEMCPY=k      the k-th cudaMemcpy returns cudaErrorIllegalAddress (700), nothing copied
//   FAIL_LAUNCH=k      the k-th cudaLaunchKernel is not run; it returns, and the next cudaGetLastError/
//                      cudaPeekAtLastError reports, cudaErrorLaunchFailure (719)
//   FAIL_SYNC=k        the k-th cudaDeviceSynchronize returns cudaErrorLaunchFailure (719)
//   FAIL_PLAN=k        the k-th cuFFT plan creation (cufftPlan2d or cufftPlanMany) returns CUFFT_ALLOC_FAILED (2)
//   FAIL_EXEC=k        the k-th cufftExecZ2Z returns CUFFT_EXEC_FAILED (6), nothing computed
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <cstdlib>
#include <cstdio>
#include <cstddef>

static long envk(const char* n) { const char* c = getenv(n); return c ? atol(c) : 0; }
template <class F> static void get(F& f, const char* n) { if (!f) f = (F)(dlsym(RTLD_NEXT, n)); }
extern "C" {
static int pending = 0;
static long n_memcpy, n_launch, n_sync, n_plan, n_exec;

int cudaMalloc(void** p, size_t n)
{
	static int (*f)(void**, size_t) = 0; get(f, "cudaMalloc");
	const char* c = getenv("CAP_BYTES");
	if (c && n > (size_t)strtoull(c, 0, 10)) { fprintf(stderr, "[shim] cudaMalloc %zu refused\n", n); return 2; }
	return f(p, n);
}
int cudaMemcpy(void* d, const void* s, size_t n, int kind)
{
	static int (*f)(void*, const void*, size_t, int) = 0; get(f, "cudaMemcpy");
	if (++n_memcpy == envk("FAIL_MEMCPY")) { fprintf(stderr, "[shim] cudaMemcpy #%ld fails\n", n_memcpy); return 700; }
	return f(d, s, n, kind);
}
struct d3 { unsigned x, y, z; };
int cudaLaunchKernel(const void* fn, d3 g, d3 b, void** a, size_t sh, void* st)
{
	static int (*f)(const void*, d3, d3, void**, size_t, void*) = 0; get(f, "cudaLaunchKernel");
	if (++n_launch == envk("FAIL_LAUNCH")) { fprintf(stderr, "[shim] kernel launch #%ld fails\n", n_launch); pending = 719; return 719; }
	return f(fn, g, b, a, sh, st);
}
int cudaGetLastError(void)
{
	static int (*f)(void) = 0; get(f, "cudaGetLastError");
	int r = f(); if (pending) { r = pending; pending = 0; } return r;
}
int cudaPeekAtLastError(void)
{
	static int (*f)(void) = 0; get(f, "cudaPeekAtLastError");
	int r = f(); if (pending) r = pending; return r;
}
int cudaDeviceSynchronize(void)
{
	static int (*f)(void) = 0; get(f, "cudaDeviceSynchronize");
	int r = f();
	if (++n_sync == envk("FAIL_SYNC")) { fprintf(stderr, "[shim] cudaDeviceSynchronize #%ld fails\n", n_sync); return 719; }
	return r;
}
int cufftPlan2d(int* plan, int nx, int ny, int type)
{
	static int (*f)(int*, int, int, int) = 0; get(f, "cufftPlan2d");
	if (++n_plan == envk("FAIL_PLAN")) { fprintf(stderr, "[shim] cufftPlan2d (plan #%ld) fails\n", n_plan); return 2; }
	return f(plan, nx, ny, type);
}
int cufftPlanMany(int* plan, int rank, int* n, int* inembed, int istride, int idist, int* onembed, int ostride, int odist, int type, int batch)
{
	static int (*f)(int*, int, int*, int*, int, int, int*, int, int, int, int) = 0; get(f, "cufftPlanMany");
	if (++n_plan == envk("FAIL_PLAN")) { fprintf(stderr, "[shim] cufftPlanMany (plan #%ld) fails\n", n_plan); return 2; }
	return f(plan, rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch);
}
int cufftExecZ2Z(int plan, void* i, void* o, int dir)
{
	static int (*f)(int, void*, void*, int) = 0; get(f, "cufftExecZ2Z");
	if (++n_exec == envk("FAIL_EXEC")) { fprintf(stderr, "[shim] cufftExecZ2Z #%ld fails\n", n_exec); return 6; }
	return f(plan, i, o, dir);
}
}
