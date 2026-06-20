/**
 * silm_gauss_fit.cu
 * SiLM MLE Gaussian PSF fitting (x, y, N, bg, sigma_x, sigma_y)
 * Input : float array [n, H, W]
 * Output: float array [n, 6]  -- x, y, N, bg, sx, sy
 *         float array [n, 7]  -- logL, CRLB_x, CRLB_y, CRLB_N, CRLB_bg, CRLB_sx, CRLB_sy
 *
 * Build to DLL with compile.bat, call from Python via ctypes.
  * Author: LI Hangfeng
 */

 
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ─────────────────────────────────────────────────────────────────────────────
//  Compile-time DLL export macro
// ─────────────────────────────────────────────────────────────────────────────
#ifdef _WIN32
  #define DLL_EXPORT __declspec(dllexport)
#else
  #define DLL_EXPORT __attribute__((visibility("default")))
#endif

// ─────────────────────────────────────────────────────────────────────────────
//  Small device helpers
// ─────────────────────────────────────────────────────────────────────────────
#define PI_F 3.141592653589793f

__device__ __forceinline__ float d_max(float a, float b){ return a > b ? a : b; }
__device__ __forceinline__ float d_min(float a, float b){ return a < b ? a : b; }

// ─────────────────────────────────────────────────────────────────────────────
//  Centre-of-mass initialisation
// ─────────────────────────────────────────────────────────────────────────────
__device__ void d_CenterOfMass2D(int sz, const float* data, float* cx, float* cy)
{
    float sumx = 0, sumy = 0, sumI = 0;
    for (int m = 0; m < sz; m++)
        for (int n = 0; n < sz; n++) {
            float v = data[sz * n + m];
            sumx += v * m;
            sumy += v * n;
            sumI += v;
        }
    if (sumI > 0) { *cx = sumx / sumI; *cy = sumy / sumI; }
    else          { *cx = (sz - 1) * 0.5f; *cy = (sz - 1) * 0.5f; }
}

// ─────────────────────────────────────────────────────────────────────────────
//  Max / min search with Gaussian-weighted estimate of peak & background
// ─────────────────────────────────────────────────────────────────────────────
__device__ void d_GaussFMaxMin2D(int sz, float sigma,
                                  const float* data,
                                  float* Nmax, float* bg)
{
    float vmax = -1e30f, vmin = 1e30f;
    for (int i = 0; i < sz * sz; i++) {
        if (data[i] > vmax) vmax = data[i];
        if (data[i] < vmin) vmin = data[i];
    }
    *Nmax = vmax;
    *bg   = vmin;
}

// ─────────────────────────────────────────────────────────────────────────────
//  2-D asymmetric Gaussian model + derivatives
//  theta = [x0, y0, N, bg, sx, sy]
//  dudt  = [dM/dx0, dM/dy0, dM/dN, dM/dbg, dM/dsx, dM/dsy]
// ─────────────────────────────────────────────────────────────────────────────
__device__ void d_DerivativeGauss2D_sigmaxy(int m, int n,
                                             const float* theta,
                                             float* dudt,
                                             float* model)
{
    float x0 = theta[0], y0 = theta[1];
    float N  = theta[2], bg = theta[3];
    float sx = theta[4], sy = theta[5];

    float dx = (float)m - x0;
    float dy = (float)n - y0;

    float ex = expf(-0.5f * dx * dx / (sx * sx));
    float ey = expf(-0.5f * dy * dy / (sy * sy));

    float gauss = N / (2.0f * PI_F * sx * sy) * ex * ey;
    *model = gauss + bg;

    dudt[0] = gauss * dx / (sx * sx);                         // dM/dx0
    dudt[1] = gauss * dy / (sy * sy);                         // dM/dy0
    dudt[2] = gauss / N;                                       // dM/dN
    dudt[3] = 1.0f;                                            // dM/dbg
    dudt[4] = gauss * (dx * dx / (sx * sx * sx) - 1.0f / sx); // dM/dsx
    dudt[5] = gauss * (dy * dy / (sy * sy * sy) - 1.0f / sy); // dM/dsy
}

// ─────────────────────────────────────────────────────────────────────────────
//  Dense 6×6 matrix inversion via Gaussian elimination with partial pivot
// ─────────────────────────────────────────────────────────────────────────────
#define NV 6

__device__ void d_MatInv6(float A[NV][NV], float Ainv[NV][NV])
{
    // Augmented matrix [A | I]
    float aug[NV][2 * NV];
    for (int i = 0; i < NV; i++) {
        for (int j = 0; j < NV; j++) {
            aug[i][j]      = A[i][j];
            aug[i][j + NV] = (i == j) ? 1.0f : 0.0f;
        }
    }
    for (int col = 0; col < NV; col++) {
        // Find pivot
        int piv = col;
        for (int row = col + 1; row < NV; row++)
            if (fabsf(aug[row][col]) > fabsf(aug[piv][col])) piv = row;
        // Swap rows
        for (int k = 0; k < 2 * NV; k++) {
            float tmp = aug[col][k]; aug[col][k] = aug[piv][k]; aug[piv][k] = tmp;
        }
        float div = aug[col][col];
        if (fabsf(div) < 1e-30f) div = 1e-30f;
        for (int k = 0; k < 2 * NV; k++) aug[col][k] /= div;
        for (int row = 0; row < NV; row++) {
            if (row == col) continue;
            float factor = aug[row][col];
            for (int k = 0; k < 2 * NV; k++)
                aug[row][k] -= factor * aug[col][k];
        }
    }
    for (int i = 0; i < NV; i++)
        for (int j = 0; j < NV; j++)
            Ainv[i][j] = aug[i][j + NV];
}

// ─────────────────────────────────────────────────────────────────────────────
//  Main fitting kernel
//  Each CUDA thread handles one PSF sub-image of size sz × sz
// ─────────────────────────────────────────────────────────────────────────────
__global__ void kernel_fit_gaussxy_mle(
    const float* __restrict__ data,   // [n, sz, sz]  row-major, C-order
    float*       fitresult,           // [n, 6]  x y N bg sx sy
    float*       fiterror,            // [n, 7]  logL CRLB_x CRLB_y CRLB_N CRLB_bg CRLB_sx CRLB_sy
    int          n,                   // number of PSFs
    int          sz,                  // sub-image size (square)
    float        psfSigma,            // initial sigma guess
    int          iterations)          // max LM iterations
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const float* sdata = data + tid * sz * sz;

    // ── Initialise parameters theta = [x0, y0, N, bg, sx, sy] ──────────────
    float theta[NV];
    float Nmax = 0.0f;
    d_CenterOfMass2D(sz, sdata, &theta[0], &theta[1]);
    d_GaussFMaxMin2D(sz, psfSigma, sdata, &Nmax, &theta[3]);
    theta[2] = d_max(0.0f, (Nmax - theta[3]) * 2.0f * PI_F * psfSigma * psfSigma);
    theta[3] = d_max(theta[3], 0.01f);
    theta[4] = psfSigma;
    theta[5] = psfSigma;

    // ── LM settings ──────────────────────────────────────────────────────────
    float maxjump[NV] = {1.0f, 1.0f, 100.0f, 2.0f, 0.5f, 0.5f};
    maxjump[2] = d_max(maxjump[2], theta[2]);
    maxjump[3] = d_max(maxjump[3], theta[3]);

    float new_update[NV], old_update[NV], old_theta[NV];
    for (int p = 0; p < NV; p++) new_update[p] = 1e13f;

    float lambda     = 0.1f;
    float scale_up   = 10.0f;
    float scale_down = 0.1f;
    float acceptance = 1.1f;
    float mu         = 1.0f + lambda;

    float new_err = 1e13f, old_err = 1e15f;

    float dudt[NV];
    float model, datai;

    // ── Iteration loop ────────────────────────────────────────────────────────
    for (int iter = 0; iter < iterations; iter++)
    {
        for (int p = 0; p < NV; p++) {
            old_update[p] = new_update[p];
            old_theta[p]  = theta[p];
        }
        float old_lambda = lambda;
        old_err = new_err;

        float M_jacob[NV]     = {};
        float M_hess[NV][NV]  = {};

        // Accumulate Jacobian & Hessian (Poisson MLE)
        for (int m = 0; m < sz; m++) {
            for (int mm = 0; mm < sz; mm++) {
                d_DerivativeGauss2D_sigmaxy(m, mm, theta, dudt, &model);
                datai = sdata[sz * mm + m];
                if (model > 1e-3f) {
                    float t1 = 1.0f - datai / model;
                    float t2 = datai / (model * model);
                    for (int p = 0; p < NV; p++) {
                        M_jacob[p] += t1 * dudt[p];
                        for (int q = 0; q < NV; q++)
                            M_hess[p][q] += t2 * dudt[p] * dudt[q];
                    }
                }
            }
        }

        // Levenberg–Marquardt damping
        for (int p = 0; p < NV; p++) M_hess[p][p] += (mu - 1.0f);

        float M_hess_inv[NV][NV];
        d_MatInv6(M_hess, M_hess_inv);

        // Newton step
        for (int p = 0; p < NV; p++) {
            new_update[p] = 0.0f;
            for (int q = 0; q < NV; q++)
                new_update[p] += M_hess_inv[p][q] * M_jacob[q];
        }

        // Constrained step with adaptive max-jump
        for (int p = 0; p < NV; p++) {
            if (new_update[p] / old_update[p] < -0.5f)
                maxjump[p] *= 0.5f;
            float u = new_update[p] / (1.0f + fabsf(new_update[p] / maxjump[p]));
            theta[p] -= u;
        }

        // Clamp parameters to physically sensible bounds
        float hw = (float)(sz - 1) * 0.5f;
        float cx = (float)(sz - 1) * 0.5f;
        theta[0] = d_max(cx - sz / 4.0f, d_min(cx + sz / 4.0f, theta[0]));
        theta[1] = d_max(cx - sz / 4.0f, d_min(cx + sz / 4.0f, theta[1]));
        theta[2] = d_max(theta[2], 1.0f);
        theta[3] = d_max(theta[3], 0.01f);
        theta[4] = d_max(0.5f, d_min((float)sz / 2.0f, theta[4]));
        theta[5] = d_max(0.5f, d_min((float)sz / 2.0f, theta[5]));

        // Evaluate new log-likelihood
        new_err = 0.0f;
        for (int m = 0; m < sz; m++) {
            for (int mm = 0; mm < sz; mm++) {
                d_DerivativeGauss2D_sigmaxy(m, mm, theta, dudt, &model);
                datai = sdata[sz * mm + m];
                if (datai > 0.0f)
                    new_err += 2.0f * ((model - datai) - datai * logf(model / datai));
                else
                    new_err += 2.0f * model;
            }
        }

        // Accept / reject via LM
        if (new_err > acceptance * old_err) {
            for (int p = 0; p < NV; p++) {
                theta[p]      = old_theta[p];
                new_update[p] = old_update[p];
            }
            lambda  = old_lambda;
            new_err = old_err;
            mu      = d_max((1.0f + lambda * scale_up) / (1.0f + lambda), 1.3f);
            lambda  = scale_up * lambda;
        }
        if (new_err < old_err) {
            lambda = scale_down * lambda;
            mu     = 1.0f + lambda;
        }
    }

    // ── Compute CRLB via Fisher information matrix ─────────────────────────
    float Mcrlb[NV][NV] = {};
    new_err = 0.0f;
    for (int m = 0; m < sz; m++) {
        for (int mm = 0; mm < sz; mm++) {
            d_DerivativeGauss2D_sigmaxy(m, mm, theta, dudt, &model);
            datai = sdata[sz * mm + m];
            if (datai > 0.0f)
                new_err += 2.0f * ((model - datai) - datai * logf(model / datai));
            else
                new_err += 2.0f * model;

            float inv_model = (model > 1e-10f) ? 1.0f / model : 0.0f;
            for (int p = 0; p < NV; p++)
                for (int q = 0; q < NV; q++)
                    Mcrlb[p][q] += dudt[p] * dudt[q] * inv_model;
        }
    }

    float Mcrlb_inv[NV][NV];
    d_MatInv6(Mcrlb, Mcrlb_inv);

    // ── Write outputs ─────────────────────────────────────────────────────────
    fiterror[tid * 7 + 0] = new_err;
    for (int m = 0; m < NV; m++)
        fiterror[tid * 7 + m + 1] = Mcrlb_inv[m][m];  // CRLB variance

    for (int m = 0; m < NV; m++)
        fitresult[tid * NV + m] = theta[m];
}

// ─────────────────────────────────────────────────────────────────────────────
//  Host-callable DLL entry point
//  data_in  : float[n * sz * sz]   C-order (n, sz, sz)
//  fit_out  : float[n * 6]         x, y, N, bg, sx, sy  per spot
//  err_out  : float[n * 7]         logL, CRLB×6          per spot
// ─────────────────────────────────────────────────────────────────────────────
extern "C" DLL_EXPORT int gaussfit_mle_sigmaxy(
    const float* data_in,
    float*       fit_out,
    float*       err_out,
    int          n,
    int          sz,
    float        psfSigma,
    int          iterations)
{
    size_t dataSz = (size_t)n * sz * sz * sizeof(float);
    size_t fitSz  = (size_t)n * NV     * sizeof(float);
    size_t errSz  = (size_t)n * 7      * sizeof(float);

    float *d_data = nullptr, *d_fit = nullptr, *d_err = nullptr;

    cudaError_t err;
    err = cudaMalloc(&d_data, dataSz); if (err) goto cleanup;
    err = cudaMalloc(&d_fit,  fitSz);  if (err) goto cleanup;
    err = cudaMalloc(&d_err,  errSz);  if (err) goto cleanup;

    err = cudaMemcpy(d_data, data_in, dataSz, cudaMemcpyHostToDevice);
    if (err) goto cleanup;

    {
        int threads = 128;
        int blocks  = (n + threads - 1) / threads;
        kernel_fit_gaussxy_mle<<<blocks, threads>>>(
            d_data, d_fit, d_err, n, sz, psfSigma, iterations);
        err = cudaGetLastError();
        if (err) goto cleanup;
        err = cudaDeviceSynchronize();
        if (err) goto cleanup;
    }

    err = cudaMemcpy(fit_out, d_fit, fitSz, cudaMemcpyDeviceToHost);
    if (err) goto cleanup;
    err = cudaMemcpy(err_out, d_err, errSz, cudaMemcpyDeviceToHost);

cleanup:
    if (d_data) cudaFree(d_data);
    if (d_fit)  cudaFree(d_fit);
    if (d_err)  cudaFree(d_err);
    return (int)err;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Convenience: query available CUDA devices and print info
// ─────────────────────────────────────────────────────────────────────────────
extern "C" DLL_EXPORT int query_cuda_devices()
{
    int ndev = 0;
    cudaGetDeviceCount(&ndev);
    for (int i = 0; i < ndev; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        printf("GPU %d: %s  (CC %d.%d)  Mem %.0f MB\n",
               i, prop.name, prop.major, prop.minor,
               prop.totalGlobalMem / 1048576.0);
    }
    return ndev;
}
