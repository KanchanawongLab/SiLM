/**
 * gmm_align.cu
 * ------------------------------------------------------------------------
 * GPU point-cloud alignment for multi-FOV SiLM calibration.
 *
 * Implements the fine-alignment model described in alignment.docx:
 *
 *   The reference FOV (FOV2) spots build a Gaussian Mixture Model
 *
 *     P(x,y) = sum_i  1/(2*pi*sx0_i*sy0_i)
 *                     * exp( -0.5 * [ (x-x0_i)^2/sx0_i^2 + (y-y0_i)^2/sy0_i^2 ] )
 *
 *   Each moving-FOV spot (x1_k, y1_k) is transformed by translation (dx,dy),
 *   anisotropic scaling (x_scale,y_scale) and rotation (angle):
 *
 *     x1_k' = ( x_scale*x1_k + dx )*cos(a) + ( y_scale*y1_k + dy )*sin(a)
 *     y1_k' = -( x_scale*x1_k + dx )*sin(a) + ( y_scale*y1_k + dy )*cos(a)
 *
 *   The objective (to MAXIMISE) is
 *
 *     Pmax = sum_k sum_i  1/(2*pi*sx0_i*sy0_i)
 *                         * exp( -0.5*[ (x1_k'-x0_i)^2/sx0_i^2
 *                                     + (y1_k'-y0_i)^2/sy0_i^2 ] )
 *
 * Instead of scipy.optimize.minimize on the CPU (one small problem at a
 * time), this kernel solves ALL 200-frame groups in parallel: one CUDA
 * block per group, threads cooperate to evaluate the analytic objective &
 * gradient, and an Adam gradient-ASCENT optimiser (with a sigma-annealing
 * schedule to widen the basin of attraction) drives the 5 parameters to the
 * maximum of Pmax for that group.
 *
 * Output per group: [dx, dy, x_scale, y_scale, angle]  (angle in radians).
 *
 * Build to DLL with compile_gmm.bat, call from Python via ctypes.
 *
 * Author: LI Hangfeng
 */

#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <math.h>

#ifdef _WIN32
  #define DLL_EXPORT __declspec(dllexport)
#else
  #define DLL_EXPORT __attribute__((visibility("default")))
#endif

#define PI_F        3.141592653589793f
#define BLOCK       256          // threads per group
#define NP          5            // dx, dy, x_scale, y_scale, angle

__device__ __forceinline__ float d_max(float a, float b){ return a > b ? a : b; }
__device__ __forceinline__ float d_min(float a, float b){ return a < b ? a : b; }

// ─────────────────────────────────────────────────────────────────────────────
//  Per-group registration kernel
//  Grid  : n_groups blocks
//  Block : BLOCK threads
//
//  ref_*  : concatenated reference (FOV2) spots for all groups
//  mov_*  : concatenated moving (FOVk) spots for all groups
//  *_off  : length (n_groups+1) prefix offsets into the concatenated arrays
// ─────────────────────────────────────────────────────────────────────────────
__global__ void kernel_gmm_align(
    const float* __restrict__ ref_x,
    const float* __restrict__ ref_y,
    const float* __restrict__ ref_sx,
    const float* __restrict__ ref_sy,
    const int*   __restrict__ ref_off,
    const float* __restrict__ mov_x,
    const float* __restrict__ mov_y,
    const int*   __restrict__ mov_off,
    float*       params_out,          // [n_groups, 5]
    float*       obj_out,             // [n_groups]  (final Pmax, may be NULL)
    int          n_groups,
    int          n_iters,
    int          enable_angle,
    int          enable_scale,
    float        anneal0,             // initial sigma inflation (>=1), decays->1
    float        lr_trans,            // Adam base step for dx,dy   (px)
    float        lr_scale,            // Adam base step for x/y_scale
    float        lr_angle,            // Adam base step for angle   (rad)
    float        scale_lo,            // lower bound on x/y_scale (e.g. 0.99)
    float        scale_hi,            // upper bound on x/y_scale (e.g. 1.01)
    float        trans_lo,            // lower bound on dx,dy  (e.g. -4)
    float        trans_hi,            // upper bound on dx,dy  (e.g.  4)
    float        angle_lo,            // lower bound on angle  (rad)
    float        angle_hi)            // upper bound on angle  (rad)
{
    int g   = blockIdx.x;
    if (g >= n_groups) return;
    int tid = threadIdx.x;

    int r0 = ref_off[g], r1 = ref_off[g + 1];
    int m0 = mov_off[g], m1 = mov_off[g + 1];
    int N  = r1 - r0;                 // reference spots
    int M  = m1 - m0;                 // moving spots

    __shared__ float sh[BLOCK * 6];   // reduction scratch (6 lanes)
    __shared__ float p[NP];           // current parameters (shared)

    // ── Degenerate group → identity transform ────────────────────────────────
    if (N < 3 || M < 3) {
        if (tid == 0) {
            params_out[g * NP + 0] = 0.0f;
            params_out[g * NP + 1] = 0.0f;
            params_out[g * NP + 2] = 1.0f;
            params_out[g * NP + 3] = 1.0f;
            params_out[g * NP + 4] = 0.0f;
            if (obj_out) obj_out[g] = 0.0f;
        }
        return;
    }

    // ── Centroid initialisation (reduce sums of mov & ref coordinates) ────────
    {
        float smx = 0, smy = 0, srx = 0, sry = 0;
        for (int k = tid; k < M; k += BLOCK) { smx += mov_x[m0 + k]; smy += mov_y[m0 + k]; }
        for (int i = tid; i < N; i += BLOCK) { srx += ref_x[r0 + i]; sry += ref_y[r0 + i]; }
        sh[tid * 6 + 0] = smx; sh[tid * 6 + 1] = smy;
        sh[tid * 6 + 2] = srx; sh[tid * 6 + 3] = sry;
        __syncthreads();
        for (int s = BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s)
                for (int c = 0; c < 4; c++)
                    sh[tid * 6 + c] += sh[(tid + s) * 6 + c];
            __syncthreads();
        }
        if (tid == 0) {
            float mmx = sh[0] / M, mmy = sh[1] / M;
            float mrx = sh[2] / N, mry = sh[3] / N;
            p[0] = d_max(trans_lo, d_min(trans_hi, mrx - mmx));   // dx init (clamped)
            p[1] = d_max(trans_lo, d_min(trans_hi, mry - mmy));   // dy init (clamped)
            p[2] = 1.0f;        // x_scale
            p[3] = 1.0f;        // y_scale
            p[4] = 0.0f;        // angle
        }
        __syncthreads();
    }

    // ── Adam state (kept by thread 0 only) ───────────────────────────────────
    float m_ad[NP] = {0,0,0,0,0};
    float v_ad[NP] = {0,0,0,0,0};
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float lr[NP] = { lr_trans, lr_trans, lr_scale, lr_scale, lr_angle };

    // ── Optimisation loop ────────────────────────────────────────────────────
    for (int it = 1; it <= n_iters; it++) {

        // sigma annealing factor f: anneal0 -> 1 (linear)
        float f    = 1.0f + (anneal0 - 1.0f) * (1.0f - (float)it / (float)n_iters);
        float finv2 = 1.0f / (f * f);

        float dx = p[0], dy = p[1], xs = p[2], ys = p[3], ang = p[4];
        float ca = cosf(ang), sa = sinf(ang);

        // per-thread partial gradient (+objective)
        float gdx = 0, gdy = 0, gxs = 0, gys = 0, gang = 0, obj = 0;

        for (int k = tid; k < M; k += BLOCK) {
            float x1 = mov_x[m0 + k];
            float y1 = mov_y[m0 + k];
            float u  = xs * x1 + dx;
            float vv = ys * y1 + dy;
            float xp =  u * ca + vv * sa;
            float yp = -u * sa + vv * ca;

            float Gx = 0, Gy = 0;      // dP/dxp_k , dP/dyp_k
            for (int i = 0; i < N; i++) {
                float sxe = ref_sx[r0 + i];
                float sye = ref_sy[r0 + i];
                float ivx = finv2 / (sxe * sxe);
                float ivy = finv2 / (sye * sye);
                float ax  = xp - ref_x[r0 + i];
                float ay  = yp - ref_y[r0 + i];
                float wgt = 1.0f / (2.0f * PI_F * f * sxe * f * sye);
                float gg  = wgt * __expf(-0.5f * (ax * ax * ivx + ay * ay * ivy));
                obj += gg;
                Gx  += -gg * ax * ivx;
                Gy  += -gg * ay * ivy;
            }
            // chain rule to parameters
            float A = Gx * ca - Gy * sa;   // shared sub-expression
            float B = Gx * sa + Gy * ca;
            gdx  += A;
            gdy  += B;
            gxs  += x1 * A;
            gys  += y1 * B;
            gang += Gx * yp - Gy * xp;
        }

        // block reduction of the 6 accumulators
        sh[tid * 6 + 0] = gdx;
        sh[tid * 6 + 1] = gdy;
        sh[tid * 6 + 2] = gxs;
        sh[tid * 6 + 3] = gys;
        sh[tid * 6 + 4] = gang;
        sh[tid * 6 + 5] = obj;
        __syncthreads();
        for (int s = BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s)
                for (int c = 0; c < 6; c++)
                    sh[tid * 6 + c] += sh[(tid + s) * 6 + c];
            __syncthreads();
        }

        // thread 0 performs the Adam ascent step
        if (tid == 0) {
            float grad[NP] = { sh[0], sh[1], sh[2], sh[3], sh[4] };
            if (!enable_angle) grad[4] = 0.0f;
            if (!enable_scale) { grad[2] = 0.0f; grad[3] = 0.0f; }

            float decay = 0.1f + 0.9f * (1.0f - (float)it / (float)n_iters);
            for (int q = 0; q < NP; q++) {
                m_ad[q] = b1 * m_ad[q] + (1.0f - b1) * grad[q];
                v_ad[q] = b2 * v_ad[q] + (1.0f - b2) * grad[q] * grad[q];
                float mh = m_ad[q] / (1.0f - powf(b1, (float)it));
                float vh = v_ad[q] / (1.0f - powf(b2, (float)it));
                p[q] += lr[q] * decay * mh / (sqrtf(vh) + eps);   // ASCENT
            }
            if (!enable_angle) p[4] = 0.0f;
            if (!enable_scale) { p[2] = 1.0f; p[3] = 1.0f; }
            // hard bounds — keep every parameter inside the physically-expected
            // band (prevents the GMM scale-collapse / large-shift degeneracy)
            p[0] = d_max(trans_lo, d_min(trans_hi, p[0]));
            p[1] = d_max(trans_lo, d_min(trans_hi, p[1]));
            p[2] = d_max(scale_lo, d_min(scale_hi, p[2]));
            p[3] = d_max(scale_lo, d_min(scale_hi, p[3]));
            p[4] = d_max(angle_lo, d_min(angle_hi, p[4]));
        }
        __syncthreads();
    }

    // ── Write result ─────────────────────────────────────────────────────────
    if (tid == 0) {
        for (int q = 0; q < NP; q++) params_out[g * NP + q] = p[q];
        if (obj_out) obj_out[g] = sh[5];
    }
}

// ─────────────────────────────────────────────────────────────────────────────
//  Host-callable DLL entry point.
//
//  All coordinate/sigma arrays are C-order float32 concatenated across groups.
//  ref_off / mov_off are int32 prefix-sum offsets of length (n_groups+1):
//      group g reference spots = indices [ref_off[g], ref_off[g+1])
//      group g moving    spots = indices [mov_off[g], mov_off[g+1])
//
//  params_out : float[n_groups*5]  ->  dx, dy, x_scale, y_scale, angle(rad)
//  obj_out    : float[n_groups]    ->  final Pmax   (may be NULL)
// ─────────────────────────────────────────────────────────────────────────────
extern "C" DLL_EXPORT int gmm_align_cuda(
    const float* ref_x, const float* ref_y,
    const float* ref_sx, const float* ref_sy, const int* ref_off,
    const float* mov_x, const float* mov_y, const int* mov_off,
    float*       params_out,
    float*       obj_out,
    int          n_groups,
    int          n_ref_total,
    int          n_mov_total,
    int          n_iters,
    int          enable_angle,
    int          enable_scale,
    float        anneal0,
    float        lr_trans,
    float        lr_scale,
    float        lr_angle,
    float        scale_lo,
    float        scale_hi,
    float        trans_lo,
    float        trans_hi,
    float        angle_lo,
    float        angle_hi)
{
    if (n_groups <= 0) return 0;

    float *drx=0,*dry=0,*drsx=0,*drsy=0,*dmx=0,*dmy=0,*dpar=0,*dobj=0;
    int   *droff=0,*dmoff=0;

    size_t szRef = (size_t)(n_ref_total > 0 ? n_ref_total : 1) * sizeof(float);
    size_t szMov = (size_t)(n_mov_total > 0 ? n_mov_total : 1) * sizeof(float);
    size_t szOff = (size_t)(n_groups + 1) * sizeof(int);
    size_t szPar = (size_t)n_groups * NP * sizeof(float);
    size_t szObj = (size_t)n_groups * sizeof(float);

    cudaError_t err;
    err = cudaMalloc(&drx,  szRef); if (err) goto cleanup;
    err = cudaMalloc(&dry,  szRef); if (err) goto cleanup;
    err = cudaMalloc(&drsx, szRef); if (err) goto cleanup;
    err = cudaMalloc(&drsy, szRef); if (err) goto cleanup;
    err = cudaMalloc(&dmx,  szMov); if (err) goto cleanup;
    err = cudaMalloc(&dmy,  szMov); if (err) goto cleanup;
    err = cudaMalloc(&droff, szOff); if (err) goto cleanup;
    err = cudaMalloc(&dmoff, szOff); if (err) goto cleanup;
    err = cudaMalloc(&dpar, szPar); if (err) goto cleanup;
    err = cudaMalloc(&dobj, szObj); if (err) goto cleanup;

    if (n_ref_total > 0) {
        err = cudaMemcpy(drx,  ref_x,  n_ref_total*sizeof(float), cudaMemcpyHostToDevice); if (err) goto cleanup;
        err = cudaMemcpy(dry,  ref_y,  n_ref_total*sizeof(float), cudaMemcpyHostToDevice); if (err) goto cleanup;
        err = cudaMemcpy(drsx, ref_sx, n_ref_total*sizeof(float), cudaMemcpyHostToDevice); if (err) goto cleanup;
        err = cudaMemcpy(drsy, ref_sy, n_ref_total*sizeof(float), cudaMemcpyHostToDevice); if (err) goto cleanup;
    }
    if (n_mov_total > 0) {
        err = cudaMemcpy(dmx, mov_x, n_mov_total*sizeof(float), cudaMemcpyHostToDevice); if (err) goto cleanup;
        err = cudaMemcpy(dmy, mov_y, n_mov_total*sizeof(float), cudaMemcpyHostToDevice); if (err) goto cleanup;
    }
    err = cudaMemcpy(droff, ref_off, szOff, cudaMemcpyHostToDevice); if (err) goto cleanup;
    err = cudaMemcpy(dmoff, mov_off, szOff, cudaMemcpyHostToDevice); if (err) goto cleanup;

    kernel_gmm_align<<<n_groups, BLOCK>>>(
        drx, dry, drsx, drsy, droff,
        dmx, dmy, dmoff,
        dpar, dobj,
        n_groups, n_iters, enable_angle, enable_scale,
        anneal0, lr_trans, lr_scale, lr_angle,
        scale_lo, scale_hi, trans_lo, trans_hi, angle_lo, angle_hi);
    err = cudaGetLastError();      if (err) goto cleanup;
    err = cudaDeviceSynchronize(); if (err) goto cleanup;

    err = cudaMemcpy(params_out, dpar, szPar, cudaMemcpyDeviceToHost); if (err) goto cleanup;
    if (obj_out)
        err = cudaMemcpy(obj_out, dobj, szObj, cudaMemcpyDeviceToHost);

cleanup:
    if (drx)  cudaFree(drx);
    if (dry)  cudaFree(dry);
    if (drsx) cudaFree(drsx);
    if (drsy) cudaFree(drsy);
    if (dmx)  cudaFree(dmx);
    if (dmy)  cudaFree(dmy);
    if (droff) cudaFree(droff);
    if (dmoff) cudaFree(dmoff);
    if (dpar) cudaFree(dpar);
    if (dobj) cudaFree(dobj);
    return (int)err;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Connectivity / device query helpers (mirror the other SiLM DLLs)
// ─────────────────────────────────────────────────────────────────────────────
extern "C" DLL_EXPORT int addone(int x) { return x + 1; }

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
