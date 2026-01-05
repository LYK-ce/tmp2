/*
 * Presented by KeJi
 * Date: 2026-01-04
 * Selective Scan Implementation using ggml_map_custom1
 * 参考: /data1/lyk/Model/Vim-main/Src/selective_scan.c
 */

#include "selective_scan.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

/* Softplus: log(1 + exp(x)) */
static inline float Softplus_F32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return logf(1.0f + expf(x));
}

/* SiLU: x * sigmoid(x) */
static inline float Silu_F32(float x) {
    return x / (1.0f + expf(-x));
}

/* 自定义算子参数结构 */
struct Selective_Scan_Params {
    struct ggml_tensor * u;
    struct ggml_tensor * delta;
    struct ggml_tensor * A;
    struct ggml_tensor * B;
    struct ggml_tensor * C;
    struct ggml_tensor * D;
    struct ggml_tensor * z;
    struct ggml_tensor * delta_bias;
    bool delta_softplus;
};

/* 参数池 */
#define MAX_SCAN_OPS 256
static struct Selective_Scan_Params g_scan_pool[MAX_SCAN_OPS];
static int g_scan_pool_idx = 0;

/**
 * Selective_Scan_F32 - Selective Scan前向计算 (Mamba-1)
 * 
 * 输入布局 (GGML列优先，线性存储):
 * - u/delta: (d_inner, seq_len, batch) 或等价的连续存储
 * - A: (d_state, d_inner)
 * - B/C: (d_state, seq_len, batch)
 * - D: (d_inner,)
 * - z: (d_inner, seq_len, batch)
 * - delta_bias: (d_inner,)
 */
static void Selective_Scan_F32(
    const float * u,
    const float * delta,
    const float * A,
    const float * B,
    const float * C,
    const float * D,
    const float * z,
    const float * delta_bias,
    float * out,
    int64_t batch,
    int64_t d_inner,
    int64_t seq_len,
    int64_t d_state,
    bool delta_softplus
) {
    const int64_t state_size = d_state * d_inner * batch;
    float * x_state = (float *)calloc(state_size, sizeof(float));
    
    for (int64_t l = 0; l < seq_len; l++) {
        for (int64_t b = 0; b < batch; b++) {
            for (int64_t d = 0; d < d_inner; d++) {
                /* 索引: (d, l, b) in (d_inner, seq_len, batch) */
                const int64_t idx_dbl = d + l * d_inner + b * d_inner * seq_len;
                
                float dt = delta[idx_dbl];
                if (delta_bias) {
                    dt += delta_bias[d];
                }
                if (delta_softplus) {
                    dt = Softplus_F32(dt);
                }
                
                const float u_val = u[idx_dbl];
                float y = 0.0f;
                
                for (int64_t n = 0; n < d_state; n++) {
                    /* A索引: (n, d) in (d_state, d_inner) */
                    const int64_t idx_a = n + d * d_state;
                    const float a_val = A[idx_a];
                    
                    /* B/C索引: (n, l, b) in (d_state, seq_len, batch) */
                    const int64_t idx_bc = n + l * d_state + b * d_state * seq_len;
                    const float b_val = B[idx_bc];
                    const float c_val = C[idx_bc];
                    
                    /* 状态索引: (n, d, b) in (d_state, d_inner, batch) */
                    const int64_t idx_x = n + d * d_state + b * d_state * d_inner;
                    
                    /* dA = exp(dt * A) */
                    const float delta_a = expf(dt * a_val);
                    /* dB*u = dt * B * u */
                    const float delta_b_u = dt * b_val * u_val;
                    
                    /* state = state * dA + dB*u */
                    x_state[idx_x] = delta_a * x_state[idx_x] + delta_b_u;
                    /* y += state * C */
                    y += c_val * x_state[idx_x];
                }
                
                /* y += u * D */
                if (D) {
                    y += D[d] * u_val;
                }
                
                /* y *= silu(z) */
                if (z) {
                    y *= Silu_F32(z[idx_dbl]);
                }
                
                out[idx_dbl] = y;
            }
        }
    }
    
    free(x_state);
}

/* 自定义算子回调 */
static void Selective_Scan_Custom_Op(
    struct ggml_tensor * dst,
    const struct ggml_tensor * a,
    int ith,
    int nth,
    void * userdata
) {
    (void)ith;
    (void)nth;
    (void)a;
    
    struct Selective_Scan_Params * params = (struct Selective_Scan_Params *)userdata;
    
    struct ggml_tensor * u = params->u;
    struct ggml_tensor * delta = params->delta;
    struct ggml_tensor * A = params->A;
    struct ggml_tensor * B = params->B;
    struct ggml_tensor * C = params->C;
    struct ggml_tensor * D = params->D;
    struct ggml_tensor * z = params->z;
    struct ggml_tensor * delta_bias = params->delta_bias;
    const bool delta_softplus = params->delta_softplus;
    
    /* 从u获取维度信息 */
    const int64_t d_inner = u->ne[0];
    const int64_t seq_len = u->ne[1];
    const int64_t batch = u->ne[2] > 0 ? u->ne[2] : 1;
    const int64_t d_state = A->ne[0];
    
    const float * u_data = (const float *)u->data;
    const float * delta_data = (const float *)delta->data;
    const float * A_data = (const float *)A->data;
    const float * B_data = (const float *)B->data;
    const float * C_data = (const float *)C->data;
    const float * D_data = D ? (const float *)D->data : NULL;
    const float * z_data = z ? (const float *)z->data : NULL;
    const float * delta_bias_data = delta_bias ? (const float *)delta_bias->data : NULL;
    float * out_data = (float *)dst->data;
    
    Selective_Scan_F32(
        u_data, delta_data, A_data, B_data, C_data,
        D_data, z_data, delta_bias_data, out_data,
        batch, d_inner, seq_len, d_state,
        delta_softplus
    );
}

/* 重置参数池 */
void ggml_selective_scan_reset_pool(void) {
    g_scan_pool_idx = 0;
}

/* 创建selective scan算子 */
struct ggml_tensor * ggml_selective_scan(
    struct ggml_context * ctx,
    struct ggml_tensor * u,
    struct ggml_tensor * delta,
    struct ggml_tensor * A,
    struct ggml_tensor * B,
    struct ggml_tensor * C,
    struct ggml_tensor * D,
    struct ggml_tensor * z,
    struct ggml_tensor * delta_bias,
    bool delta_softplus
) {
    GGML_ASSERT(u != NULL);
    GGML_ASSERT(delta != NULL);
    GGML_ASSERT(A != NULL);
    GGML_ASSERT(B != NULL);
    GGML_ASSERT(C != NULL);
    GGML_ASSERT(g_scan_pool_idx < MAX_SCAN_OPS);
    
    /* 从参数池分配独立的参数结构 */
    struct Selective_Scan_Params * params = &g_scan_pool[g_scan_pool_idx++];
    
    params->u = u;
    params->delta = delta;
    params->A = A;
    params->B = B;
    params->C = C;
    params->D = D;
    params->z = z;
    params->delta_bias = delta_bias;
    params->delta_softplus = delta_softplus;
    
    /*
     * 关键修复: ggml_map_custom1只对第一个输入建立依赖
     * 需要创建虚拟依赖链，确保所有输入张量在计算时已被计算
     * 方案: u_dep = u + 0 * elem(delta) + 0 * elem(A) + ...
     */
    
    /* 创建虚拟依赖: u_dep = u + 0*delta[0,0,0] + 0*A[0,0] + ... */
    /* 使用 ggml_view_1d 获取第一个元素，然后乘以0加到u上 */
    struct ggml_tensor* delta_elem = ggml_view_1d(ctx, delta, 1, 0);
    struct ggml_tensor* A_elem = ggml_view_1d(ctx, A, 1, 0);
    struct ggml_tensor* B_elem = ggml_view_1d(ctx, B, 1, 0);
    struct ggml_tensor* C_elem = ggml_view_1d(ctx, C, 1, 0);
    
    /* 合并成一个累加 */
    struct ggml_tensor* dep_sum = ggml_add(ctx, delta_elem, A_elem);
    dep_sum = ggml_add(ctx, dep_sum, B_elem);
    dep_sum = ggml_add(ctx, dep_sum, C_elem);
    
    if (D) {
        struct ggml_tensor* D_elem = ggml_view_1d(ctx, D, 1, 0);
        dep_sum = ggml_add(ctx, dep_sum, D_elem);
    }
    if (z) {
        struct ggml_tensor* z_elem = ggml_view_1d(ctx, z, 1, 0);
        dep_sum = ggml_add(ctx, dep_sum, z_elem);
    }
    if (delta_bias) {
        struct ggml_tensor* db_elem = ggml_view_1d(ctx, delta_bias, 1, 0);
        dep_sum = ggml_add(ctx, dep_sum, db_elem);
    }
    
    /* dep_sum乘以0，变成0但保持依赖 */
    struct ggml_tensor* zero_dep = ggml_scale(ctx, dep_sum, 0.0f);
    
    /* 广播加到u上 (不改变u的值，但建立依赖) */
    struct ggml_tensor* u_with_deps = ggml_add(ctx, u, zero_dep);
    
    /* 用带依赖的u调用map_custom1 */
    struct ggml_tensor * result = ggml_map_custom1(
        ctx, u_with_deps, Selective_Scan_Custom_Op, 1, params
    );
    
    return result;
}
