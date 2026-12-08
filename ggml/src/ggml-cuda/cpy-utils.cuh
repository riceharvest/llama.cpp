#pragma once

#include "ggml-common.h"
#include "convert.cuh"

static __device__ __forceinline__ int best_index_int8(int n, const int8_t * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static __device__ void quantize_f32_q4_0_block(const float * __restrict__ x, block_q4_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK4_0/2 + j]*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q4_1_block(const float * __restrict__ x, block_q4_1 * __restrict__ y) {
    float vmin = FLT_MAX;
    float vmax = -FLT_MAX;

    for (int j = 0; j < QK4_1; ++j) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = (vmax - vmin) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = vmin;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (x[0       + j] - vmin)*id;
        const float x1 = (x[QK4_1/2 + j] - vmin)*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 0.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q5_0_block(const float * __restrict__ x, block_q5_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK5_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -16;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK5_0/2 + j]*id;

        const uint8_t xi0 = min(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = min(31, (int8_t)(x1 + 16.5f));

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q5_1_block(const float * __restrict__ x, block_q5_1 * __restrict__ y) {
    float min = x[0];
    float max = x[0];

    for (int j = 1; j < QK5_1; ++j) {
        const float v = x[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d  = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (x[0       + j] - min)*id;
        const float x1 = (x[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q8_0_block(const float * __restrict__ x, block_q8_0 * __restrict__ y) {
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = x[j];
        amax = fmaxf(amax, fabsf(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = x[j]*id;
        y->qs[j] = roundf(x0);
    }
}

static __device__ void quantize_f32_iq4_nl_block(const float * __restrict__ x, block_iq4_nl * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_NL; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    float d = vmax / kvalues_iq4nl[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = x[0        + j]*id;
        const float x1 = x[QK4_NL/2 + j]*id;
        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl, x1);
        y->qs[j] = xi0 | (xi1 << 4);
        const float v0 = kvalues_iq4nl[xi0];
        const float v1 = kvalues_iq4nl[xi1];
        const float w0 = x[0        + j]*x[0        + j];
        const float w1 = x[QK4_NL/2 + j]*x[QK4_NL/2 + j];
        sumqx += w0*v0*x[j] + w1*v1*x[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;
    }

    y->d = sumq2 > 0 ? sumqx/sumq2 : d;
}

static __device__ __forceinline__ uint8_t mkv2_nearest_idx_dev(float z) {
    const float a = fabsf(z);
    const uint8_t hi = a > 0.9815988f ? 1u : 0u;
    return z < 0.0f ? (uint8_t)(1u - hi) : (uint8_t)(2u + hi);
}

static __device__ __forceinline__ uint8_t mkv4_nearest_idx_dev(float z) {
    const float a = fabsf(z);
    uint8_t p;
    if (a < 1.0992518f) {
        if (a < 0.5224036f) {
            p = a < 0.2582235f ? 0u : 1u;
        } else {
            p = a < 0.7995509f ? 2u : 3u;
        }
    } else {
        if (a < 1.84353315f) {
            p = a < 1.4371046f ? 4u : 5u;
        } else {
            p = a < 2.40080475f ? 6u : 7u;
        }
    }
    return z < 0.0f ? (uint8_t)(7u - p) : (uint8_t)(8u + p);
}

static __device__ void quantize_f32_mkv2_block(const float * __restrict__ x, block_mkv2 * __restrict__ y) {
    float yy = 0.0f;
    for (int j = 0; j < QK_MKV2; ++j) {
        yy += x[j] * x[j];
    }
    const float sigma = sqrtf(yy * (1.0f / (float)QK_MKV2));
    const float inv_sigma = sigma > 0.0f ? (1.0f / sigma) : 0.0f;

    float cy = 0.0f;
    float cc = 0.0f;
    for (int b = 0; b < QK_MKV2 / 4; ++b) {
        uint8_t packed = 0;
        for (int m = 0; m < 4; ++m) {
            const float v = x[b * 4 + m];
            const uint8_t q = mkv2_nearest_idx_dev(v * inv_sigma);
            const float c = kvalues_mkv2[q];
            cy += c * v;
            cc += c * c;
            packed |= (uint8_t)(q << (m * 2));
        }
        y->qs[b] = packed;
    }
    const float scale = (sigma > 0.0f) ? ((cc > 1e-12f) ? (cy / cc) : sigma) : 0.0f;
    y->d = __float2half(scale);
}

static __device__ void quantize_f32_mkv4_block(const float * __restrict__ x, block_mkv4 * __restrict__ y) {
    float yy = 0.0f;
    for (int j = 0; j < QK_MKV4; ++j) {
        yy += x[j] * x[j];
    }
    const float sigma = sqrtf(yy * (1.0f / (float)QK_MKV4));
    const float inv_sigma = sigma > 0.0f ? (1.0f / sigma) : 0.0f;

    float cy = 0.0f;
    float cc = 0.0f;
    for (int b = 0; b < QK_MKV4 / 2; ++b) {
        const float v0 = x[b * 2 + 0];
        const float v1 = x[b * 2 + 1];
        const uint8_t q0 = mkv4_nearest_idx_dev(v0 * inv_sigma);
        const uint8_t q1 = mkv4_nearest_idx_dev(v1 * inv_sigma);
        const float c0 = kvalues_mkv4[q0];
        const float c1 = kvalues_mkv4[q1];
        cy += c0 * v0 + c1 * v1;
        cc += c0 * c0 + c1 * c1;
        y->qs[b] = (uint8_t)(q0 | (q1 << 4));
    }
    const float scale = (sigma > 0.0f) ? ((cc > 1e-12f) ? (cy / cc) : sigma) : 0.0f;
    y->d = __float2half(scale);
}

// Wrapper functions for cpy.cu compatibility
static __device__ void cpy_blck_f32_q4_0(const char * cxi, char * cdsti) {
    quantize_f32_q4_0_block((const float *)cxi, (block_q4_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q4_1(const char * cxi, char * cdsti) {
    quantize_f32_q4_1_block((const float *)cxi, (block_q4_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_0(const char * cxi, char * cdsti) {
    quantize_f32_q5_0_block((const float *)cxi, (block_q5_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_1(const char * cxi, char * cdsti) {
    quantize_f32_q5_1_block((const float *)cxi, (block_q5_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q8_0(const char * cxi, char * cdsti) {
    quantize_f32_q8_0_block((const float *)cxi, (block_q8_0 *)cdsti);
}

static __device__ void cpy_blck_f32_iq4_nl(const char * cxi, char * cdsti) {
    quantize_f32_iq4_nl_block((const float *)cxi, (block_iq4_nl *)cdsti);
}

static __device__ void cpy_blck_f32_mkv2(const char * cxi, char * cdsti) {
    quantize_f32_mkv2_block((const float *)cxi, (block_mkv2 *)cdsti);
}

static __device__ void cpy_blck_f32_mkv4(const char * cxi, char * cdsti) {
    quantize_f32_mkv4_block((const float *)cxi, (block_mkv4 *)cdsti);
}

template<typename src_t, typename dst_t>
static __device__ void cpy_1_scalar(const char * cxi, char * cdsti) {
    *(dst_t *) cdsti = ggml_cuda_cast<dst_t>(*(const src_t *) cxi);
}
