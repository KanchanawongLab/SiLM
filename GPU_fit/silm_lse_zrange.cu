/*
 * SiLM z-fitting:  LSE  +  Levenberg-Marquardt  +  configurable multi-start
 * --------------------------------------------------------------------------
 * Why LSE (not Poisson MLE)?
 *   The previous version used Poisson MLE:
 *       t1 = 1 - data/model, t2 = data/model^2,
 *       new_err = sum( model - data*ln(model) ).
 *   Because new_err can take large NEGATIVE values (e.g. ~ -N*ln(N) per
 *   angle), the LM rejection criterion
 *       if (new_err > acceptance * old_err)   // acceptance = 1.1
 *   reverses its meaning when the errors are negative: small improvements
 *   look like "got worse" and are wrongly rejected. mu blows up after the
 *   first iteration, the LM step shrinks to ~0 nm, and theta[0] gets stuck
 *   at the seed value. With N starts this manifests as N discrete z-layers
 *   in the output. -> SWITCHED BACK TO LSE.
 *
 *   If you ever want true Poisson MLE, also replace the rejection check
 *   with a sign-safe form, e.g.
 *       if (new_err > old_err)            // strict monotone decrease
 *   or  if (new_err - old_err > 0.1f * fabsf(old_err))   // 10% tol
 * --------------------------------------------------------------------------
 *
 * Multi-start (runtime-configurable):
 *   n_z_starts <= 1  -> single fit at midpoint of [zmin, zmax]  ("no spread")
 *   n_z_starts >= 2  -> n_z_starts uniformly spaced starts in  [zmin, zmax],
 *                       run LM from each, keep the global LSE-best.
 *
 * theta[0] = z [nm]
 * theta[1] = amplitude scaling factor (NOT photon count)
 *
 * Exported functions (signature UNCHANGED from previous version):
 *   void pysilmfitz(data, absrTE, anglerTE, zfact,
 *                   sz_mea, sz_angle, iterations,
 *                   fitresult, fiterror, fit_mode,
 *                   zrange, interval,
 *                   n_z_starts)
 *   void addone(arr, idx)
 *   void refit_z_perpoint(..., n_z_starts, zmin_arr, zmax_arr)   [viewer]
 *
 * Output layout (UNCHANGED):
 *   fitresult[i*2 + 0..1]  = [z_nm, A_scale]
 *   fiterror [i*3 + 0..2]  = [LSE residual, CRLB_var_z, CRLB_var_A]
 *
 * Author: LI Hangfeng
 */

 
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  define EXPORT __declspec(dllexport)
#else
#  define EXPORT
#endif


/* =========================================================
 *  gpusilmlib.cuh inlined  (UNCHANGED)
 * ========================================================= */

__device__ float kernel_cumax(float a, float b) { return a > b ? a : b; }
__device__ float kernel_cumin(float a, float b) { return a < b ? a : b; }

__device__ void kernel_silmMaxMin(const float *arr, float *vmax, float *vmin, int sz)
{
    *vmax = arr[0]; *vmin = arr[0];
    for (int i = 1; i < sz; i++) {
        if (arr[i] > *vmax) *vmax = arr[i];
        if (arr[i] < *vmin) *vmin = arr[i];
    }
}

__device__ void kernel_MatInvN(float *M, float *Minv, float *diag, int N)
{
    float aug[4][8];
    int i, j;
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++) {
            aug[i][j]     = M[i * N + j];
            aug[i][j + N] = (i == j) ? 1.0f : 0.0f;
        }
    }
    for (int col = 0; col < N; col++) {
        float piv = aug[col][col];
        if (fabsf(piv) < 1e-12f) piv = 1e-12f;
        for (j = 0; j < 2 * N; j++) aug[col][j] /= piv;
        for (int row = 0; row < N; row++) {
            if (row == col) continue;
            float f = aug[row][col];
            for (j = 0; j < 2 * N; j++)
                aug[row][j] -= f * aug[col][j];
        }
    }
    for (i = 0; i < N; i++) {
        for (j = 0; j < N; j++)
            Minv[i * N + j] = aug[i][j + N];
        diag[i] = Minv[i * N + i];
    }
}


/* =========================================================
 *  GPU connectivity test kernel
 * ========================================================= */
__global__ void kernel_addone(unsigned int *arr, int idx)
{
    arr[idx] += 1;
}


/* =========================================================
 *  Main CUDA Kernel  (LSE + LM + multi-start)
 * ========================================================= */
__global__ void kernel_silmfitz_lsezrange(
    float       *data,
    const float *absrTE,
    const float *anglerTE,
    const float *zfact,
    float       *fitresult,
    float       *fiterror,
    const int    iterations,
    int          sz,
    const int   *zrange,
    const float *interval,
    int          n_z_starts,         /* runtime # of multi-start points */
    int          n_total,            /* number of spots (bounds guard)  */
    const float *zmin_pp,            /* optional per-point zmin (or NULL) */
    const float *zmax_pp)            /* optional per-point zmax (or NULL) */
{
    const int NV = 2;
    float dudt[NV];

    int tx        = threadIdx.x;
    int bx        = blockIdx.x;
    int BlockSize = blockDim.x;
    int tid       = blockDim.x * blockIdx.x + threadIdx.x;

    float theta[NV];
    float maxjump[NV] = {20.0f, 100.0f};

    /* Bounds guard: the grid is rounded up to a multiple of the block
     * size, so the last block has threads with no spot to fit.  Without
     * this check they read and write past the end of the arrays.      */
    if (tid >= n_total) return;

    const float *sdata = data + sz * (bx * BlockSize + tx);
    const int    sz1   = sz;

    /* ---- Initial amplitude (same as reference) ---- */
    float Nmin;
    kernel_silmMaxMin(sdata, &theta[1], &Nmin, sz1);
    float amptemp = (theta[1] - Nmin) / 2.0f;
    theta[1] = amptemp;

    /* ---- Compute actual z range from zrange/interval ---- */
    float zmin = zrange[0] * interval[0];
    float zmax = zrange[1] * interval[0];
    if (zmin_pp && zmax_pp) {            /* per-point range (viewer refit) */
        zmin = zmin_pp[tid];
        zmax = zmax_pp[tid];
    }

    /* ---- Decide actual number of start points ----
     *   n_z_starts <= 1 : single fit from midpoint   ("no spreading")
     *   n_z_starts >= 2 : true multi-start global search
     */
    int n_starts = (n_z_starts <= 1) ? 1 : n_z_starts;

    float model, modela, datai;
    float zfact1;

    int   iii = 0, m = 0;
    float thetaGlob[NV];
    thetaGlob[0] = 0.5f * (zmin + zmax);
    thetaGlob[1] = amptemp;
    float errGlob = 1e15f;

    float new_err  = 1e12f, old_err = 1e15f;
    float lambda   = 0.1f, scale_up = 10.0f, scale_down = 0.1f, acceptance = 1.1f;
    float new_lambda = lambda, old_lambda;
    float new_update[NV] = {1e13f, 1e13f};
    float old_update[NV], old_theta[NV];

    float M_jacob[NV]       = {0};
    float M_hession[NV][NV] = {{1.0f, 0.0f}, {0.0f, 2.0f}};
    float Minv_hession[NV][NV];
    float diagMinv_hession[NV];
    int   p = 0, q = 0;

    kernel_MatInvN(*M_hession, *Minv_hession, diagMinv_hession, NV);

    /* =========================================================
     *  Multi-start loop
     * ========================================================= */
    for (iii = 0; iii < n_starts; iii++) {

        /* Choose initial z value */
        float z0;
        if (n_starts == 1) {
            z0 = 0.5f * (zmin + zmax);
        } else {
            z0 = zmin + (zmax - zmin) * (iii + 0.5f) / (float)n_starts;
        }

        theta[0]   = z0;
        theta[1]   = amptemp;
        new_err    = 1e12f;
        old_err    = 1e15f;
        lambda     = 0.1f;
        scale_up   = 10.0f;
        scale_down = 0.1f;
        acceptance = 1.1f;
        new_lambda = lambda;

        /* Reset maxjump (independent for each start) */
        maxjump[0] = 20.0f;
        maxjump[1] = 100.0f;

        float t1 = 0.0f, t2 = 0.0f;
        float mu  = 1.0f + new_lambda;
        int   kk1 = 0;

        for (kk1 = 0; kk1 < iterations; kk1++) {

            memset(M_jacob,   0, NV     * sizeof(float));
            memset(M_hession, 0, NV * NV * sizeof(float));

            for (int jj = 0; jj < NV; jj++) {
                old_update[jj] = new_update[jj];
                old_theta[jj]  = theta[jj];
            }
            old_lambda = new_lambda;
            old_err    = new_err;

            /* ---- Iterate over all angles (LSE) ---- */
            for (m = 0; m < sz; m++) {
                zfact1 = zfact[m];
                modela = (1 + pow(absrTE[m], 2)
                          + 2 * absrTE[m] * cos(zfact1 * theta[0] + anglerTE[m]));
                model  = theta[1] * modela;
                datai  = sdata[m];

                dudt[1] = modela;
                dudt[0] = theta[1] * (-2 * zfact1 * absrTE[m]
                          * sin(zfact1 * theta[0] + anglerTE[m]));

                if (model > 10e-3f) {
                    /* ====== LSE (chi-square) ======
                     *   t1 = model - data    (gradient coefficient)
                     *   t2 = 1               (Hessian coefficient)
                     */
                    t1 = model - datai;
                    t2 = 1.0f;
                }

                for (p = 0; p < NV; p++) {
                    M_jacob[p] += t1 * dudt[p];
                    for (q = 0; q < NV; q++)
                        M_hession[p][q] += t2 * dudt[p] * dudt[q];
                }
            }

            for (p = 0; p < NV; p++)
                M_hession[p][p] += (mu - 1.0f);

            kernel_MatInvN(*M_hession, *Minv_hession, diagMinv_hession, NV);

            for (p = 0; p < NV; p++) {
                new_update[p] = 0.0f;
                for (q = 0; q < NV; q++)
                    new_update[p] += Minv_hession[p][q] * M_jacob[q];
            }

            for (p = 0; p < NV; p++) {
                if (new_update[p] / old_update[p] < -0.5f)
                    maxjump[p] *= 0.5f;
                new_update[p] /= (1.0f + fabsf(new_update[p] / maxjump[p]));
                theta[p] -= new_update[p];
            }

            /* Boundary: clamp to [zmin, zmax] */
            theta[0] = kernel_cumax(theta[0], zmin);
            theta[0] = kernel_cumin(theta[0], zmax);
            theta[1] = kernel_cumax(theta[1], 1.0f);

            /* LSE chi-square error (always non-negative) */
            new_err = 0.0f;
            for (m = 0; m < sz; m++) {
                zfact1 = zfact[m];
                modela = (1 + pow(absrTE[m], 2)
                          + 2 * absrTE[m] * cos(zfact1 * theta[0] + anglerTE[m]));
                model  = theta[1] * modela;
                datai  = sdata[m];
                new_err += pow(model - datai, 2);
            }

            if (fabsf((new_err - old_err) / new_err) < 1e-10f)
                break;

            /* Rejection: works correctly because new_err and old_err are
             * both non-negative under LSE.                                */
            if (new_err > acceptance * old_err) {
                for (p = 0; p < NV; p++) {
                    theta[p]      = old_theta[p];
                    new_update[p] = old_update[p];
                }
                new_lambda = old_lambda;
                new_err    = old_err;
                mu = kernel_cumax(
                    (1.0f + new_lambda * scale_up) / (1.0f + new_lambda),
                    1.3f);
                new_lambda = scale_up * new_lambda;
            }

        } /* end LM */

        if (new_err < errGlob) {
            errGlob      = new_err;
            thetaGlob[0] = theta[0];
            thetaGlob[1] = theta[1];
        }

    } /* end multi-start */

    /* Restore global optimum */
    for (m = 0; m < NV; m++)
        theta[m] = thetaGlob[m];


    /* =========================================================
     *  CRLB computation (UNCHANGED; the Poisson Fisher info form
     *  used here is the conventional reporting choice and does
     *  not affect the fit itself).
     * ========================================================= */
    float Mcrlb[NV][NV]  = {0};
    float Mcrlb_inv[NV][NV];
    float diagMcrlb_inv[NV];

    new_err = 0.0f;
    for (m = 0; m < sz; m++) {
        zfact1 = zfact[m];
        modela = (1 + pow(absrTE[m], 2)
                  + 2 * absrTE[m] * cos(zfact1 * theta[0] + anglerTE[m]));
        model  = theta[1] * modela;
        datai  = sdata[m];

        dudt[1] = modela;
        dudt[0] = theta[1] * (-2 * zfact1 * absrTE[m]
                  * sin(zfact1 * theta[0] + anglerTE[m]));

        new_err += pow((model - datai), 2);   /* LSE residual reported */

        for (p = 0; p < NV; p++)
            for (q = 0; q < NV; q++)
                Mcrlb[p][q] += dudt[p] * dudt[q] / model;
    }

    kernel_MatInvN(*Mcrlb, *Mcrlb_inv, diagMcrlb_inv, NV);

    /* Output layout identical to original */
    fiterror[tid * 3 + 0] = new_err;
    for (m = 0; m < NV; m++)
        fiterror[tid * 3 + m + 1] = diagMcrlb_inv[m];

    for (m = 0; m < NV; m++)
        fitresult[tid * NV + m] = theta[m];
}


/* =========================================================
 *  Exported C functions
 * ========================================================= */
extern "C" {

EXPORT void addone(unsigned int *arr, int idx)
{
    unsigned int *d_arr;
    cudaMalloc(&d_arr, (idx + 1) * sizeof(unsigned int));
    cudaMemcpy(d_arr, arr, (idx + 1) * sizeof(unsigned int), cudaMemcpyHostToDevice);
    kernel_addone<<<1, 1>>>(d_arr, idx);
    cudaDeviceSynchronize();
    cudaMemcpy(arr, d_arr, (idx + 1) * sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaFree(d_arr);
}

EXPORT void pysilmfitz(
    float  *data,
    float  *absrTE,
    float  *anglerTE,
    float  *zfact,
    size_t  sz_mea,
    size_t  sz_angle,
    size_t  iterations,
    float  *fitresult,
    float  *fiterror,
    size_t  fit_mode,
    int    *zrange,
    float  *interval,
    int     n_z_starts)
{
    cudaError_t err;
    float *d_data, *d_absrTE, *d_anglerTE, *d_zfact;
    float *d_fitresult, *d_fiterror;
    int   *d_zrange;
    float *d_interval;

#define CK(x) do { \
    err = (x); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d  %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        return; \
    } \
} while(0)

    if (sz_mea == 0 || sz_angle == 0) return;

    CK(cudaMalloc(&d_data,      sz_mea * sz_angle * sizeof(float)));
    CK(cudaMalloc(&d_absrTE,    sz_angle * sizeof(float)));
    CK(cudaMalloc(&d_anglerTE,  sz_angle * sizeof(float)));
    CK(cudaMalloc(&d_zfact,     sz_angle * sizeof(float)));
    CK(cudaMalloc(&d_fitresult, sz_mea * 2 * sizeof(float)));
    CK(cudaMalloc(&d_fiterror,  sz_mea * 3 * sizeof(float)));
    CK(cudaMalloc(&d_zrange,    2 * sizeof(int)));
    CK(cudaMalloc(&d_interval,  1 * sizeof(float)));

    CK(cudaMemcpy(d_data,     data,     sz_mea * sz_angle * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_absrTE,   absrTE,   sz_angle * sizeof(float),          cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_anglerTE, anglerTE, sz_angle * sizeof(float),          cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_zfact,    zfact,    sz_angle * sizeof(float),          cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_zrange,   zrange,   2 * sizeof(int),                   cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_interval, interval, 1 * sizeof(float),                 cudaMemcpyHostToDevice));

    int blockSize = 128;
    int gridSize  = (int)((sz_mea + blockSize - 1) / blockSize);

    kernel_silmfitz_lsezrange<<<gridSize, blockSize>>>(
        d_data, d_absrTE, d_anglerTE, d_zfact,
        d_fitresult, d_fiterror,
        (int)iterations, (int)sz_angle,
        d_zrange, d_interval,
        n_z_starts, (int)sz_mea, NULL, NULL);

    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());

    CK(cudaMemcpy(fitresult, d_fitresult, sz_mea * 2 * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(fiterror,  d_fiterror,  sz_mea * 3 * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_data);      cudaFree(d_absrTE);
    cudaFree(d_anglerTE);  cudaFree(d_zfact);
    cudaFree(d_fitresult); cudaFree(d_fiterror);
    cudaFree(d_zrange);    cudaFree(d_interval);

#undef CK
}

/* ---------------------------------------------------------------------
 *  refit_z_perpoint  —  used by silm_viewer.py ("Refit" buttons)
 *
 *  Same LSE + LM + multi-start fit as pysilmfitz, but every spot has its
 *  own [zmin_arr[i], zmax_arr[i]] search range.
 *
 *  fitresult[i*2 + 0..1] = [z_nm, A_scale]
 *  fiterror [i*3 + 0..2] = [LSE residual, CRLB_var_z, CRLB_var_A]
 * --------------------------------------------------------------------- */
EXPORT void refit_z_perpoint(
    float  *data,
    float  *absrTE,
    float  *anglerTE,
    float  *zfact,
    size_t  sz_mea,
    size_t  sz_angle,
    size_t  iterations,
    float  *fitresult,
    float  *fiterror,
    int     n_z_starts,
    float  *zmin_arr,
    float  *zmax_arr)
{
    cudaError_t err;
    float *d_data = NULL, *d_absrTE = NULL, *d_anglerTE = NULL, *d_zfact = NULL;
    float *d_fitresult = NULL, *d_fiterror = NULL;
    float *d_zmin = NULL, *d_zmax = NULL;
    int   *d_zrange = NULL;
    float *d_interval = NULL;
    int    h_zrange[2] = {0, 1};
    float  h_interval  = 1.0f;

    if (sz_mea == 0 || sz_angle == 0) return;

#define CK(x) do { \
    err = (x); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d  %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        goto cleanup; \
    } \
} while(0)

    CK(cudaMalloc(&d_data,      sz_mea * sz_angle * sizeof(float)));
    CK(cudaMalloc(&d_absrTE,    sz_angle * sizeof(float)));
    CK(cudaMalloc(&d_anglerTE,  sz_angle * sizeof(float)));
    CK(cudaMalloc(&d_zfact,     sz_angle * sizeof(float)));
    CK(cudaMalloc(&d_fitresult, sz_mea * 2 * sizeof(float)));
    CK(cudaMalloc(&d_fiterror,  sz_mea * 3 * sizeof(float)));
    CK(cudaMalloc(&d_zmin,      sz_mea * sizeof(float)));
    CK(cudaMalloc(&d_zmax,      sz_mea * sizeof(float)));
    CK(cudaMalloc(&d_zrange,    2 * sizeof(int)));
    CK(cudaMalloc(&d_interval,  1 * sizeof(float)));

    CK(cudaMemcpy(d_data,     data,     sz_mea * sz_angle * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_absrTE,   absrTE,   sz_angle * sizeof(float),          cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_anglerTE, anglerTE, sz_angle * sizeof(float),          cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_zfact,    zfact,    sz_angle * sizeof(float),          cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_zmin,     zmin_arr, sz_mea * sizeof(float),            cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_zmax,     zmax_arr, sz_mea * sizeof(float),            cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_zrange,   h_zrange, 2 * sizeof(int),                   cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_interval, &h_interval, sizeof(float),                  cudaMemcpyHostToDevice));

    {
        int blockSize = 128;
        int gridSize  = (int)((sz_mea + blockSize - 1) / blockSize);
        kernel_silmfitz_lsezrange<<<gridSize, blockSize>>>(
            d_data, d_absrTE, d_anglerTE, d_zfact,
            d_fitresult, d_fiterror,
            (int)iterations, (int)sz_angle,
            d_zrange, d_interval,
            n_z_starts, (int)sz_mea, d_zmin, d_zmax);
    }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    CK(cudaMemcpy(fitresult, d_fitresult, sz_mea * 2 * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(fiterror,  d_fiterror,  sz_mea * 3 * sizeof(float), cudaMemcpyDeviceToHost));

cleanup:
    cudaFree(d_data);      cudaFree(d_absrTE);
    cudaFree(d_anglerTE);  cudaFree(d_zfact);
    cudaFree(d_fitresult); cudaFree(d_fiterror);
    cudaFree(d_zmin);      cudaFree(d_zmax);
    cudaFree(d_zrange);    cudaFree(d_interval);
#undef CK
}

} /* extern "C" */
