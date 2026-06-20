/**
 * gaussfit_Nbg.cu
 * 
 * SiLM MLE fitting: given n Gaussian PSF patches (n x H x W),
 * with known (x, y, sigma_x, sigma_y), fit photon number N and background bg
 * using Poisson maximum likelihood + Levenberg-Marquardt optimization.
 *
 * Model:
 *   I(m, mm) = N * Gx(m, x, sx) * Gy(mm, y, sy) + bg
 *   where Gx = integral of Gaussian over pixel [m-0.5, m+0.5]
 *
 * Compile:  see compile.bat
 * Python:   see gaussfit_Nbg.py
  * Author: LI Hangfeng
 */

 
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>


// -----------------------------------------------------------------------
// Device helpers
// -----------------------------------------------------------------------

#define PI_F  3.14159265358979323846f
#define SQRT2 1.41421356237309504880f

__device__ __forceinline__ float d_max(float a, float b){ return a > b ? a : b; }
__device__ __forceinline__ float d_min(float a, float b){ return a < b ? a : b; }

/** erf approximation (Horner form, max error ~1.2e-7) */
__device__ __forceinline__ float d_erf(float x)
{
    return erff(x);   // use CUDA built-in
}

/**
 * Integrated Gaussian pixel value and its derivative w.r.t. mu.
 *   val = 0.5 * [erf((m+0.5-mu)/(sqrt2*s)) - erf((m-0.5-mu)/(sqrt2*s))]
 *   dval/dmu = [gauss(m-0.5-mu,s) - gauss(m+0.5-mu,s)] / s
 */
__device__ void intGauss1D(int m, float mu, float sigma,
                            float *val, float *dval_dmu)
{
    float s2 = SQRT2 * sigma;
    float a  = (m + 0.5f - mu) / s2;
    float b  = (m - 0.5f - mu) / s2;
    *val      = 0.5f * (erff(a) - erff(b));
    // derivative: d(erf(u))/du = 2/sqrt(pi)*exp(-u^2)
    float da  = expf(-a*a) / (sqrtf(PI_F) * SQRT2 * sigma);
    float db  = expf(-b*b) / (sqrtf(PI_F) * SQRT2 * sigma);
    *dval_dmu = db - da;   // d(val)/d(mu) — note sign convention
}

// -----------------------------------------------------------------------
// Kernel: one thread = one spot
// -----------------------------------------------------------------------

/**
 * kernel_fit_Nbg
 *
 * Inputs (device pointers):
 *   data      [n * H * W]  float, row-major: spot i -> data + i*H*W
 *   x_pos     [n]          sub-pixel x center (col direction, 0-based)
 *   y_pos     [n]          sub-pixel y center (row direction, 0-based)
 *   sigma_x   [n]
 *   sigma_y   [n]
 *   n, H, W   sizes
 *   iterations  LM iterations
 *
 * Outputs (device pointers):
 *   fit_N     [n]   fitted photon number
 *   fit_bg    [n]   fitted background (photons/pixel)
 *   crlb_N    [n]   Cramér-Rao lower bound sqrt for N
 *   crlb_bg   [n]   CRLB sqrt for bg
 *   llr       [n]   final log-likelihood ratio (goodness of fit)
 */
__global__ void kernel_fit_Nbg(
    const float * __restrict__ data,
    const float * __restrict__ x_pos,
    const float * __restrict__ y_pos,
    const float * __restrict__ sigma_x,
    const float * __restrict__ sigma_y,
    int n, int H, int W, int iterations,
    float *fit_N,
    float *fit_bg,
    float *crlb_N,
    float *crlb_bg,
    float *llr)
{
    const int NV = 2;   // theta = [N, bg]

    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= n) return;

    // ---- load PSF parameters for this spot ----
    float cx  = x_pos[tid];
    float cy  = y_pos[tid];
    float sx  = sigma_x[tid];
    float sy  = sigma_y[tid];

    const float *patch = data + (size_t)tid * H * W;

    // ---- initial parameter estimate ----
    float maxv = -1e30f, minv = 1e30f;
    for (int i = 0; i < H*W; i++){
        float v = patch[i];
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
    }
    float theta[NV];
    theta[1] = d_max(minv, 0.01f);                             // bg
    theta[0] = d_max((maxv - theta[1]) * 2.0f * PI_F * sx * sy, 1.0f); // N

    float maxjump[NV] = { d_max(theta[0], 100.0f),
                          d_max(theta[1],   2.0f) };

    // ---- LM variables ----
    float lambda       = 0.1f;
    float scale_up     = 10.0f;
    float scale_down   = 0.1f;
    float acceptance   = 1.1f;

    float new_err  = 1e15f;
    float old_err  = 1e15f;
    float mu       = 1.0f + lambda;

    float new_update[NV] = {1e13f, 1e13f};
    float old_update[NV];
    float old_theta[NV];

    // ---- pre-allocate accumulator arrays ----
    // (small NV=2, all on registers/local)
    float M_jacob[NV];
    float M_hess[NV][NV];
    float Minv[NV][NV];

    // ---- LM iterations ----
    for (int kk = 0; kk < iterations; kk++)
    {
        // save state
        old_err = new_err;
        for (int p = 0; p < NV; p++){
            old_update[p] = new_update[p];
            old_theta[p]  = theta[p];
        }
        float old_lambda = lambda;

        // reset accumulators
        for (int p = 0; p < NV; p++){
            M_jacob[p] = 0.0f;
            for (int q = 0; q < NV; q++) M_hess[p][q] = 0.0f;
        }

        // sum over pixels
        for (int row = 0; row < H; row++){
            float Gy, dGy_dy;
            intGauss1D(row, cy, sy, &Gy, &dGy_dy);

            for (int col = 0; col < W; col++){
                float Gx, dGx_dx;
                intGauss1D(col, cx, sx, &Gx, &dGx_dx);

                float model = theta[0] * Gx * Gy + theta[1];
                model = d_max(model, 1e-6f);

                // dudt[0] = dmodel/dN  = Gx*Gy
                // dudt[1] = dmodel/dbg = 1
                float dudt[NV];
                dudt[0] = Gx * Gy;
                dudt[1] = 1.0f;

                float datav = patch[row * W + col];
                float t1 = 1.0f - datav / model;
                float t2 = datav / (model * model);

                for (int p = 0; p < NV; p++){
                    M_jacob[p] += t1 * dudt[p];
                    for (int q = 0; q < NV; q++)
                        M_hess[p][q] += t2 * dudt[p] * dudt[q];
                }
            }
        }

        // add LM damping to diagonal
        for (int p = 0; p < NV; p++)
            M_hess[p][p] += (mu - 1.0f);

        // 2x2 matrix inversion (analytical)
        float det = M_hess[0][0]*M_hess[1][1] - M_hess[0][1]*M_hess[1][0];
        if (fabsf(det) < 1e-30f) det = 1e-30f;
        float inv_det = 1.0f / det;
        Minv[0][0] =  M_hess[1][1] * inv_det;
        Minv[0][1] = -M_hess[0][1] * inv_det;
        Minv[1][0] = -M_hess[1][0] * inv_det;
        Minv[1][1] =  M_hess[0][0] * inv_det;

        // compute update
        for (int p = 0; p < NV; p++){
            new_update[p] = 0.0f;
            for (int q = 0; q < NV; q++)
                new_update[p] += Minv[p][q] * M_jacob[q];
        }

        // apply update with jump clamping
        for (int p = 0; p < NV; p++){
            if (new_update[p] * old_update[p] < -0.5f)
                maxjump[p] *= 0.5f;
            float scaled = new_update[p] / (1.0f + fabsf(new_update[p] / maxjump[p]));
            theta[p] -= scaled;
        }
        theta[0] = d_max(theta[0], 1.0f);
        theta[1] = d_max(theta[1], 0.01f);

        // compute new log-likelihood error
        new_err = 0.0f;
        for (int row = 0; row < H; row++){
            float Gy, dGy_dy;
            intGauss1D(row, cy, sy, &Gy, &dGy_dy);
            for (int col = 0; col < W; col++){
                float Gx, dGx_dx;
                intGauss1D(col, cx, sx, &Gx, &dGx_dx);
                float model = theta[0] * Gx * Gy + theta[1];
                model = d_max(model, 1e-6f);
                float datav = patch[row * W + col];
                if (datav > 0.0f)
                    new_err += 2.0f * ((model - datav) - datav * logf(model / datav));
                else
                    new_err += 2.0f * model;
            }
        }

        // LM update/reject
        if (new_err > acceptance * old_err){
            for (int p = 0; p < NV; p++){
                theta[p]      = old_theta[p];
                new_update[p] = old_update[p];
            }
            lambda  = scale_up * old_lambda;
            new_err = old_err;
            mu = d_max((1.0f + lambda * scale_up) / (1.0f + lambda), 1.3f);
        } else if (new_err < old_err) {
            lambda = scale_down * lambda;
            mu = 1.0f + lambda;
        }
    } // end LM loop

    // ---- compute CRLB via Fisher information matrix ----
    float Fisher[NV][NV] = {{0,0},{0,0}};
    float final_err = 0.0f;

    for (int row = 0; row < H; row++){
        float Gy, dGy_dy;
        intGauss1D(row, cy, sy, &Gy, &dGy_dy);
        for (int col = 0; col < W; col++){
            float Gx, dGx_dx;
            intGauss1D(col, cx, sx, &Gx, &dGx_dx);
            float model = theta[0] * Gx * Gy + theta[1];
            model = d_max(model, 1e-6f);

            float dudt[NV];
            dudt[0] = Gx * Gy;
            dudt[1] = 1.0f;

            float datav = patch[row * W + col];
            if (datav > 0.0f)
                final_err += 2.0f * ((model - datav) - datav * logf(model / datav));
            else
                final_err += 2.0f * model;

            for (int p = 0; p < NV; p++)
                for (int q = 0; q < NV; q++)
                    Fisher[p][q] += dudt[p] * dudt[q] / model;
        }
    }

    // invert 2x2 Fisher matrix
    float fdet = Fisher[0][0]*Fisher[1][1] - Fisher[0][1]*Fisher[1][0];
    if (fabsf(fdet) < 1e-30f) fdet = 1e-30f;
    float finv_det = 1.0f / fdet;
    float crlb_N_sq  = Fisher[1][1] * finv_det;
    float crlb_bg_sq = Fisher[0][0] * finv_det;

    // ---- write outputs ----
    fit_N[tid]   = theta[0];
    fit_bg[tid]  = theta[1];
    crlb_N[tid]  = sqrtf(d_max(crlb_N_sq,  0.0f));
    crlb_bg[tid] = sqrtf(d_max(crlb_bg_sq, 0.0f));
    llr[tid]     = final_err;
}

// -----------------------------------------------------------------------
// Host-side DLL entry point
// -----------------------------------------------------------------------

#ifdef _WIN32
  #define EXPORT extern "C" __declspec(dllexport)
#else
  #define EXPORT extern "C"
#endif

/**
 * fit_Nbg_cuda
 *
 * All pointer arguments are HOST pointers (ordinary CPU memory).
 *
 * @param h_data      [n * H * W]  input image patches (row-major, spot-major)
 * @param h_x         [n]          x (column) centers, 0-based, sub-pixel
 * @param h_y         [n]          y (row)    centers, 0-based, sub-pixel
 * @param h_sx        [n]          sigma_x values
 * @param h_sy        [n]          sigma_y values
 * @param n           number of spots
 * @param H           patch height  (rows)
 * @param W           patch width   (columns)
 * @param iterations  LM iterations (100–300 recommended)
 * @param h_N         [out n]      fitted photon numbers
 * @param h_bg        [out n]      fitted background (photons/pixel)
 * @param h_crlbN     [out n]      CRLB standard deviation for N
 * @param h_crlbBg    [out n]      CRLB standard deviation for bg
 * @param h_llr       [out n]      log-likelihood ratio
 * @return  0 on success, non-zero on CUDA error
 */
EXPORT int fit_Nbg_cuda(
    const float *h_data,
    const float *h_x,
    const float *h_y,
    const float *h_sx,
    const float *h_sy,
    int n, int H, int W, int iterations,
    float *h_N,
    float *h_bg,
    float *h_crlbN,
    float *h_crlbBg,
    float *h_llr)
{
    cudaError_t err;

    size_t data_bytes = (size_t)n * H * W * sizeof(float);
    size_t vec_bytes  = (size_t)n       * sizeof(float);

    // allocate device memory
    float *d_data, *d_x, *d_y, *d_sx, *d_sy;
    float *d_N, *d_bg, *d_crlbN, *d_crlbBg, *d_llr;

    err = cudaMalloc(&d_data,  data_bytes); if(err) { fprintf(stderr,"cudaMalloc data: %s\n",cudaGetErrorString(err)); return (int)err; }
    err = cudaMalloc(&d_x,     vec_bytes);  if(err) goto free_data;
    err = cudaMalloc(&d_y,     vec_bytes);  if(err) goto free_x;
    err = cudaMalloc(&d_sx,    vec_bytes);  if(err) goto free_y;
    err = cudaMalloc(&d_sy,    vec_bytes);  if(err) goto free_sx;
    err = cudaMalloc(&d_N,     vec_bytes);  if(err) goto free_sy;
    err = cudaMalloc(&d_bg,    vec_bytes);  if(err) goto free_N;
    err = cudaMalloc(&d_crlbN, vec_bytes);  if(err) goto free_bg;
    err = cudaMalloc(&d_crlbBg,vec_bytes);  if(err) goto free_crlbN;
    err = cudaMalloc(&d_llr,   vec_bytes);  if(err) goto free_crlbBg;

    // copy inputs to device
    cudaMemcpy(d_data, h_data, data_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x,    h_x,   vec_bytes,  cudaMemcpyHostToDevice);
    cudaMemcpy(d_y,    h_y,   vec_bytes,  cudaMemcpyHostToDevice);
    cudaMemcpy(d_sx,   h_sx,  vec_bytes,  cudaMemcpyHostToDevice);
    cudaMemcpy(d_sy,   h_sy,  vec_bytes,  cudaMemcpyHostToDevice);

    // launch kernel: 128 threads/block
    {
        int threads = 128;
        int blocks  = (n + threads - 1) / threads;
        kernel_fit_Nbg<<<blocks, threads>>>(
            d_data, d_x, d_y, d_sx, d_sy,
            n, H, W, iterations,
            d_N, d_bg, d_crlbN, d_crlbBg, d_llr);

        err = cudaGetLastError();
        if(err){ fprintf(stderr,"kernel launch: %s\n",cudaGetErrorString(err)); }
        cudaDeviceSynchronize();
    }

    // copy outputs back
    cudaMemcpy(h_N,     d_N,      vec_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bg,    d_bg,     vec_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_crlbN, d_crlbN,  vec_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_crlbBg,d_crlbBg, vec_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_llr,   d_llr,    vec_bytes, cudaMemcpyDeviceToHost);

    // free device memory
    cudaFree(d_llr);
free_crlbBg: cudaFree(d_crlbBg);
free_crlbN:  cudaFree(d_crlbN);
free_bg:     cudaFree(d_bg);
free_N:      cudaFree(d_N);
free_sy:     cudaFree(d_sy);
free_sx:     cudaFree(d_sx);
free_y:      cudaFree(d_y);
free_x:      cudaFree(d_x);
free_data:   cudaFree(d_data);

    return (int)err;
}

/**
 * get_device_count — utility for Python to check CUDA availability
 */
EXPORT int get_device_count()
{
    int cnt = 0;
    cudaGetDeviceCount(&cnt);
    return cnt;
}
