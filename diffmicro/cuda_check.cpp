/*
This file is part of diffmicro.

    Diffmicro is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    Diffmicro is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Diffmicro.  If not, see <https://www.gnu.org/licenses/>.
*/

/*!
\file cuda_check.cpp
See cuda_check.h.
*/

#include "cuda_check.h"
#include "diffmicro_progress.h"

#include <string>

const char* cufft_result_string(cufftResult r)
{
	// by number: some of the names were removed from newer cuFFT headers
	static const char* const names[] = {
		"success", "invalid plan", "allocation failed", "invalid type", "invalid value", "internal error",
		"execution failed", "setup failed", "invalid size", "unaligned data", "incomplete parameter list",
		"invalid device", "parse error", "no workspace", "not implemented", "license error", "not supported" };
	const int i = (int)r;
	if ((0 <= i) && (i < (int)(sizeof(names) / sizeof(names[0])))) return names[i];
	return "unknown cuFFT error";
}

// "cudaMemcpy(a, b, n, kind)" -> "cudaMemcpy"; "path/correlation.cu" -> "correlation.cu"
static std::string call_name(const char* what)
{
	std::string s(what);
	const size_t p = s.find('(');
	if (std::string::npos != p) s.resize(p);
	while ((0 < s.size()) && (' ' == s[s.size() - 1])) s.resize(s.size() - 1);
	return s;
}

static std::string where(const char* file, int line)
{
	std::string f(file);
	const size_t p = f.find_last_of("/\\");
	if (std::string::npos != p) f = f.substr(p + 1);
	return f + ":" + std::to_string(line);
}

void cuda_check_call(cudaError_t e, const char* what, const char* file, int line)
{
	if (cudaSuccess == e) return;
	run_fail(std::string("CUDA error \"") + cudaGetErrorString(e) + "\" in " + call_name(what) + " (" + where(file, line) + ")");
}

void cufft_check_call(cufftResult r, const char* what, const char* file, int line)
{
	if (CUFFT_SUCCESS == r) return;
	run_fail(std::string("cuFFT error \"") + cufft_result_string(r) + "\" (" + std::to_string((int)r) + ") in " +
		call_name(what) + " (" + where(file, line) + ")");
}

void cuda_check_launch(const char* what, const char* file, int line)
{
	const cudaError_t e = cudaGetLastError();
	if (cudaSuccess == e) return;
	run_fail(std::string("CUDA error \"") + cudaGetErrorString(e) + "\" in the launch of the kernel " + what + " (" + where(file, line) + ")");
}
