/*
 * Presented by KeJi
 * Date: 2026-01-05
 * Vision Mamba CPU Implementation using GGML
 * 使用ggml_map_custom1自定义算子实现selective scan
 * 支持双向selective scan (bimamba_type=v2)
 * 简化版本：只返回最终输出tensor
 */

#include "vision_mamba.h"
#include "selective_scan.h"
#include "ggml.h"
#include "ggml-cpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * Vision_Mamba - Vision Mamba前向传播 (单向)
 * @return: 最终输出张量 (seqlen, d_model, batch)
 */
struct ggml_tensor* Vision_Mamba(
    struct ggml_context* ctx,
    struct ggml_tensor* input,
    struct ggml_tensor* in_proj_weight,
    struct ggml_tensor* A_log,
    struct ggml_tensor* A_b_log,
    struct ggml_tensor* conv1d_weight_f16,
    struct ggml_tensor* conv1d_bias,
    struct ggml_tensor* x_proj_weight,
    struct ggml_tensor* dt_proj_weight,
    struct ggml_tensor* dt_proj_bias,
    struct ggml_tensor* D,
    struct ggml_tensor* out_proj_weight,
    int d_conv,
    int seqlen,
    int dt_rank,
    int d_state
) {
    (void)A_b_log; /* 单向模式不使用A_b */
    
    /* Step 1: xz输入投影 */
    struct ggml_tensor* xz = ggml_mul_mat(ctx, in_proj_weight, input);
    
    /* Step 2: 计算A矩阵 A = -exp(A_log) */
    struct ggml_tensor* exp_A = ggml_exp(ctx, A_log);
    struct ggml_tensor* A = ggml_neg(ctx, exp_A);
    
    /* Step 3: x, z切分 */
    int64_t d_inner = xz->ne[0] / 2;
    int64_t seq_batch = xz->ne[1];
    int64_t batch = seq_batch / seqlen;
    
    struct ggml_tensor* x_view = ggml_view_2d(ctx, xz, d_inner, seq_batch,
                                              xz->nb[1], 0);
    struct ggml_tensor* x = ggml_cont(ctx, x_view);
    
    struct ggml_tensor* z_view = ggml_view_2d(ctx, xz, d_inner, seq_batch,
                                              xz->nb[1], d_inner * sizeof(float));
    struct ggml_tensor* z = ggml_cont(ctx, z_view);
    
    /* Step 4: 因果卷积 */
    struct ggml_tensor* x_permuted = ggml_permute(ctx, x, 1, 0, 2, 3);
    struct ggml_tensor* x_3d = ggml_reshape_3d(ctx, ggml_cont(ctx, x_permuted), seqlen, d_inner, batch);
    
    struct ggml_tensor* conv_out = ggml_conv_1d_dw(ctx, conv1d_weight_f16, x_3d,
                                                    1, d_conv - 1, 1);
    
    struct ggml_tensor* conv_truncated = ggml_view_3d(ctx, conv_out,
                                                       seqlen, d_inner, batch,
                                                       conv_out->nb[1], conv_out->nb[2], 0);
    
    struct ggml_tensor* bias_3d = ggml_reshape_3d(ctx, conv1d_bias, 1, d_inner, 1);
    struct ggml_tensor* conv_biased = ggml_add(ctx, conv_truncated, bias_3d);
    struct ggml_tensor* x_conv = ggml_silu(ctx, conv_biased);
    
    /* Step 5: x_proj投影和dt/B/C计算 */
    struct ggml_tensor* x_conv_permuted = ggml_permute(ctx, x_conv, 1, 0, 2, 3);
    struct ggml_tensor* x_conv_2d = ggml_reshape_2d(ctx, ggml_cont(ctx, x_conv_permuted), d_inner, seqlen * batch);
    
    struct ggml_tensor* x_dbl = ggml_mul_mat(ctx, x_proj_weight, x_conv_2d);
    
    int64_t seq_batch_len = x_dbl->ne[1];
    
    struct ggml_tensor* dt_raw_view = ggml_view_2d(ctx, x_dbl, dt_rank, seq_batch_len,
                                                    x_dbl->nb[1], 0);
    struct ggml_tensor* dt_raw = ggml_cont(ctx, dt_raw_view);
    
    struct ggml_tensor* B_raw_view = ggml_view_2d(ctx, x_dbl, d_state, seq_batch_len,
                                                   x_dbl->nb[1], dt_rank * sizeof(float));
    struct ggml_tensor* B_raw = ggml_cont(ctx, B_raw_view);
    
    struct ggml_tensor* C_raw_view = ggml_view_2d(ctx, x_dbl, d_state, seq_batch_len,
                                                   x_dbl->nb[1], (dt_rank + d_state) * sizeof(float));
    struct ggml_tensor* C_raw = ggml_cont(ctx, C_raw_view);
    
    struct ggml_tensor* dt_projected = ggml_mul_mat(ctx, dt_proj_weight, dt_raw);
    
    struct ggml_tensor* dt_3d_tmp = ggml_reshape_3d(ctx, dt_projected, d_inner, seqlen, batch);
    struct ggml_tensor* dt = ggml_permute(ctx, dt_3d_tmp, 1, 0, 2, 3);
    dt = ggml_cont(ctx, dt);
    
    struct ggml_tensor* B_3d_tmp = ggml_reshape_3d(ctx, B_raw, d_state, seqlen, batch);
    struct ggml_tensor* B = ggml_permute(ctx, B_3d_tmp, 1, 0, 2, 3);
    B = ggml_cont(ctx, B);
    
    struct ggml_tensor* C_3d_tmp = ggml_reshape_3d(ctx, C_raw, d_state, seqlen, batch);
    struct ggml_tensor* C = ggml_permute(ctx, C_3d_tmp, 1, 0, 2, 3);
    C = ggml_cont(ctx, C);
    
    /* Step 6: Selective Scan */
    struct ggml_tensor* u_ssm = ggml_permute(ctx, x_conv, 1, 0, 2, 3);
    u_ssm = ggml_cont(ctx, u_ssm);
    
    struct ggml_tensor* delta_ssm = ggml_permute(ctx, dt, 1, 0, 2, 3);
    delta_ssm = ggml_cont(ctx, delta_ssm);
    
    struct ggml_tensor* B_ssm = ggml_permute(ctx, B, 1, 0, 2, 3);
    B_ssm = ggml_cont(ctx, B_ssm);
    
    struct ggml_tensor* C_ssm = ggml_permute(ctx, C, 1, 0, 2, 3);
    C_ssm = ggml_cont(ctx, C_ssm);
    
    struct ggml_tensor* z_ssm = ggml_reshape_3d(ctx, z, d_inner, seqlen, batch);
    
    struct ggml_tensor* y_ssm = ggml_selective_scan(
        ctx, u_ssm, delta_ssm, A, B_ssm, C_ssm,
        D, z_ssm, dt_proj_bias, true
    );
    
    struct ggml_tensor* y = ggml_permute(ctx, y_ssm, 1, 0, 2, 3);
    y = ggml_cont(ctx, y);
    
    /* Step 7: out_proj */
    int64_t d_model = out_proj_weight->ne[1];
    
    struct ggml_tensor* y_permuted = ggml_permute(ctx, y, 1, 0, 2, 3);
    struct ggml_tensor* y_2d = ggml_reshape_2d(ctx, ggml_cont(ctx, y_permuted), d_inner, seqlen * batch);
    
    struct ggml_tensor* out_2d = ggml_mul_mat(ctx, out_proj_weight, y_2d);
    
    struct ggml_tensor* out_3d = ggml_reshape_3d(ctx, out_2d, d_model, seqlen, batch);
    struct ggml_tensor* out = ggml_permute(ctx, out_3d, 1, 0, 2, 3);
    out = ggml_cont(ctx, out);
    
    return out;
}

/**
 * Load_Float_Bin - 从二进制文件加载float数组
 */
float* Load_Float_Bin(const char* filename, int size) {
    FILE* fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "Error: Cannot open file %s\n", filename);
        return NULL;
    }
    
    float* data = (float*)malloc(size * sizeof(float));
    if (!data) {
        fprintf(stderr, "Error: Memory allocation failed\n");
        fclose(fp);
        return NULL;
    }
    
    size_t read_count = fread(data, sizeof(float), size, fp);
    if (read_count != (size_t)size) {
        fprintf(stderr, "Error: Expected %d elements, read %zu\n", size, read_count);
        free(data);
        fclose(fp);
        return NULL;
    }
    
    fclose(fp);
    return data;
}

/**
 * Save_Float_Bin - 保存float数组到二进制文件
 */
int Save_Float_Bin(const char* filename, const float* data, int size) {
    FILE* fp = fopen(filename, "wb");
    if (!fp) {
        fprintf(stderr, "Error: Cannot create file %s\n", filename);
        return -1;
    }
    
    size_t write_count = fwrite(data, sizeof(float), size, fp);
    fclose(fp);
    
    if (write_count != (size_t)size) {
        fprintf(stderr, "Error: Write failed\n");
        return -1;
    }
    
    return 0;
}

/**
 * Print_Tensor_3D - 打印3D张量
 */
void Print_Tensor_3D(const float* data, int d0, int d1, int d2, const char* name) {
    printf("%s shape: (%d, %d, %d)\n", name, d0, d1, d2);
    for (int i = 0; i < d0; i++) {
        printf("  [%d]:\n", i);
        for (int j = 0; j < d1; j++) {
            printf("    [%d]: ", j);
            for (int k = 0; k < d2; k++) {
                int idx = i * d1 * d2 + j * d2 + k;
                printf("%.4f ", data[idx]);
            }
            printf("\n");
        }
    }
}

/**
 * Print_Tensor_2D - 打印2D张量
 */
void Print_Tensor_2D(const float* data, int d0, int d1, const char* name) {
    printf("%s shape: (%d, %d)\n", name, d0, d1);
    for (int i = 0; i < d0; i++) {
        printf("  [%d]: ", i);
        for (int j = 0; j < d1; j++) {
            int idx = i * d1 + j;
            printf("%.4f ", data[idx]);
        }
        printf("\n");
    }
}

/**
 * Flip_Last_Dim_Custom_F32 - 自定义算子: 沿最后一维翻转3D张量
 * 用于ggml_map_custom1
 */
static void Flip_Last_Dim_Custom_F32(struct ggml_tensor* dst, const struct ggml_tensor* src, int ith, int nth, void* userdata) {
    (void)ith;
    (void)nth;
    (void)userdata;
    
    float* dst_data = (float*)dst->data;
    const float* src_data = (const float*)src->data;
    
    int64_t ne0 = src->ne[0];
    int64_t ne1 = src->ne[1];
    int64_t ne2 = src->ne[2];
    
    for (int64_t b = 0; b < ne2; b++) {
        for (int64_t c = 0; c < ne1; c++) {
            for (int64_t t = 0; t < ne0; t++) {
                int64_t src_idx = t + c * ne0 + b * ne0 * ne1;
                int64_t dst_idx = (ne0 - 1 - t) + c * ne0 + b * ne0 * ne1;
                dst_data[dst_idx] = src_data[src_idx];
            }
        }
    }
}

/**
 * ggml_flip_last_dim - 沿最后一个维度翻转张量
 */
struct ggml_tensor* ggml_flip_last_dim(
    struct ggml_context* ctx,
    struct ggml_tensor* tensor
) {
    struct ggml_tensor* result = ggml_map_custom1(
        ctx, tensor, Flip_Last_Dim_Custom_F32, 1, NULL
    );
    return result;
}

/**
 * Vision_Mamba_Bidirectional - Vision Mamba双向前向传播 (bimamba_type=v2)
 * @return: 最终输出张量 (seqlen, d_model, batch)
 */
struct ggml_tensor* Vision_Mamba_Bidirectional(
    struct ggml_context* ctx,
    struct ggml_tensor* input,
    struct ggml_tensor* in_proj_weight,
    struct ggml_tensor* A_log,
    struct ggml_tensor* A_b_log,
    struct ggml_tensor* conv1d_weight_f16,
    struct ggml_tensor* conv1d_bias,
    struct ggml_tensor* conv1d_b_weight_f16,
    struct ggml_tensor* conv1d_b_bias,
    struct ggml_tensor* x_proj_weight,
    struct ggml_tensor* x_proj_b_weight,
    struct ggml_tensor* dt_proj_weight,
    struct ggml_tensor* dt_proj_bias,
    struct ggml_tensor* dt_proj_b_weight,
    struct ggml_tensor* dt_proj_b_bias,
    struct ggml_tensor* D,
    struct ggml_tensor* D_b,
    struct ggml_tensor* out_proj_weight,
    int d_conv,
    int seqlen,
    int dt_rank,
    int d_state,
    bool if_divide_out
) {
    /* Step 1: xz输入投影 */
    struct ggml_tensor* xz = ggml_mul_mat(ctx, in_proj_weight, input);
    
    /* Step 2: 计算A矩阵 A = -exp(A_log) */
    struct ggml_tensor* exp_A = ggml_exp(ctx, A_log);
    struct ggml_tensor* A = ggml_neg(ctx, exp_A);

    /* Step 3: 计算A_b矩阵 A_b = -exp(A_b_log) */
    struct ggml_tensor* exp_A_b = ggml_exp(ctx, A_b_log);
    struct ggml_tensor* A_b = ggml_neg(ctx, exp_A_b);
    
    /* Step 4: x, z切分 */
    int64_t d_inner = xz->ne[0] / 2;
    int64_t seq_batch = xz->ne[1];
    int64_t batch = seq_batch / seqlen;
    
    struct ggml_tensor* x_view = ggml_view_2d(ctx, xz, d_inner, seq_batch,
                                              xz->nb[1], 0);
    struct ggml_tensor* x = ggml_cont(ctx, x_view);
    
    struct ggml_tensor* z_view = ggml_view_2d(ctx, xz, d_inner, seq_batch,
                                              xz->nb[1], d_inner * sizeof(float));
    struct ggml_tensor* z = ggml_cont(ctx, z_view);
    
    /* Step 5: 正向因果卷积 */
    struct ggml_tensor* x_permuted = ggml_permute(ctx, x, 1, 0, 2, 3);
    struct ggml_tensor* x_3d = ggml_reshape_3d(ctx, ggml_cont(ctx, x_permuted), seqlen, d_inner, batch);
    
    struct ggml_tensor* conv_out = ggml_conv_1d_dw(ctx, conv1d_weight_f16, x_3d,
                                                    1, d_conv - 1, 1);
    
    struct ggml_tensor* conv_truncated = ggml_view_3d(ctx, conv_out,
                                                       seqlen, d_inner, batch,
                                                       conv_out->nb[1], conv_out->nb[2], 0);
    
    struct ggml_tensor* bias_3d = ggml_reshape_3d(ctx, conv1d_bias, 1, d_inner, 1);
    struct ggml_tensor* conv_biased = ggml_add(ctx, conv_truncated, bias_3d);
    struct ggml_tensor* x_conv = ggml_silu(ctx, conv_biased);
    
    /* Step 6: 正向x_proj投影和dt/B/C计算 */
    struct ggml_tensor* x_conv_permuted = ggml_permute(ctx, x_conv, 1, 0, 2, 3);
    struct ggml_tensor* x_conv_2d = ggml_reshape_2d(ctx, ggml_cont(ctx, x_conv_permuted), d_inner, seqlen * batch);
    
    struct ggml_tensor* x_dbl = ggml_mul_mat(ctx, x_proj_weight, x_conv_2d);
    
    int64_t seq_batch_len = x_dbl->ne[1];
    
    struct ggml_tensor* dt_raw_view = ggml_view_2d(ctx, x_dbl, dt_rank, seq_batch_len,
                                                    x_dbl->nb[1], 0);
    struct ggml_tensor* dt_raw = ggml_cont(ctx, dt_raw_view);
    
    struct ggml_tensor* B_raw_view = ggml_view_2d(ctx, x_dbl, d_state, seq_batch_len,
                                                   x_dbl->nb[1], dt_rank * sizeof(float));
    struct ggml_tensor* B_raw = ggml_cont(ctx, B_raw_view);
    
    struct ggml_tensor* C_raw_view = ggml_view_2d(ctx, x_dbl, d_state, seq_batch_len,
                                                   x_dbl->nb[1], (dt_rank + d_state) * sizeof(float));
    struct ggml_tensor* C_raw = ggml_cont(ctx, C_raw_view);
    
    struct ggml_tensor* dt_projected = ggml_mul_mat(ctx, dt_proj_weight, dt_raw);
    
    struct ggml_tensor* dt_3d_tmp = ggml_reshape_3d(ctx, dt_projected, d_inner, seqlen, batch);
    struct ggml_tensor* dt = ggml_permute(ctx, dt_3d_tmp, 1, 0, 2, 3);
    dt = ggml_cont(ctx, dt);
    
    struct ggml_tensor* B_3d_tmp = ggml_reshape_3d(ctx, B_raw, d_state, seqlen, batch);
    struct ggml_tensor* B = ggml_permute(ctx, B_3d_tmp, 1, 0, 2, 3);
    B = ggml_cont(ctx, B);
    
    struct ggml_tensor* C_3d_tmp = ggml_reshape_3d(ctx, C_raw, d_state, seqlen, batch);
    struct ggml_tensor* C = ggml_permute(ctx, C_3d_tmp, 1, 0, 2, 3);
    C = ggml_cont(ctx, C);
    
    /* Step 7: 正向Selective Scan */
    struct ggml_tensor* u_ssm = ggml_permute(ctx, x_conv, 1, 0, 2, 3);
    u_ssm = ggml_cont(ctx, u_ssm);
    
    struct ggml_tensor* delta_ssm = ggml_permute(ctx, dt, 1, 0, 2, 3);
    delta_ssm = ggml_cont(ctx, delta_ssm);
    
    struct ggml_tensor* B_ssm = ggml_permute(ctx, B, 1, 0, 2, 3);
    B_ssm = ggml_cont(ctx, B_ssm);
    
    struct ggml_tensor* C_ssm = ggml_permute(ctx, C, 1, 0, 2, 3);
    C_ssm = ggml_cont(ctx, C_ssm);
    
    struct ggml_tensor* z_ssm = ggml_reshape_3d(ctx, z, d_inner, seqlen, batch);
    
    struct ggml_tensor* y_ssm = ggml_selective_scan(
        ctx, u_ssm, delta_ssm, A, B_ssm, C_ssm,
        D, z_ssm, dt_proj_bias, true
    );
    
    struct ggml_tensor* y = ggml_permute(ctx, y_ssm, 1, 0, 2, 3);
    y = ggml_cont(ctx, y);
    
    /* Step 8: xz.flip([-1]) - 反转序列维度 */
    struct ggml_tensor* xz_permuted = ggml_permute(ctx, xz, 1, 0, 2, 3);
    struct ggml_tensor* xz_3d = ggml_reshape_3d(ctx, ggml_cont(ctx, xz_permuted), seqlen, d_inner * 2, batch);
    
    struct ggml_tensor* xz_flipped_3d = ggml_flip_last_dim(ctx, xz_3d);
    
    struct ggml_tensor* xz_flipped_permuted = ggml_permute(ctx, xz_flipped_3d, 1, 0, 2, 3);
    struct ggml_tensor* xz_flipped = ggml_reshape_2d(ctx, ggml_cont(ctx, xz_flipped_permuted), d_inner * 2, seq_batch);
    
    /* Step 9: 从翻转的xz分离x_b和z_b */
    struct ggml_tensor* x_b_view = ggml_view_2d(ctx, xz_flipped, d_inner, seq_batch,
                                                 xz_flipped->nb[1], 0);
    struct ggml_tensor* x_b = ggml_cont(ctx, x_b_view);
    
    struct ggml_tensor* z_b_view = ggml_view_2d(ctx, xz_flipped, d_inner, seq_batch,
                                                 xz_flipped->nb[1], d_inner * sizeof(float));
    struct ggml_tensor* z_b = ggml_cont(ctx, z_b_view);
    
    /* Step 10: 反向因果卷积 */
    struct ggml_tensor* x_b_permuted = ggml_permute(ctx, x_b, 1, 0, 2, 3);
    struct ggml_tensor* x_b_3d = ggml_reshape_3d(ctx, ggml_cont(ctx, x_b_permuted), seqlen, d_inner, batch);
    
    struct ggml_tensor* conv_b_out = ggml_conv_1d_dw(ctx, conv1d_b_weight_f16, x_b_3d,
                                                      1, d_conv - 1, 1);
    
    struct ggml_tensor* conv_b_truncated = ggml_view_3d(ctx, conv_b_out,
                                                         seqlen, d_inner, batch,
                                                         conv_b_out->nb[1], conv_b_out->nb[2], 0);
    
    struct ggml_tensor* bias_b_3d = ggml_reshape_3d(ctx, conv1d_b_bias, 1, d_inner, 1);
    struct ggml_tensor* conv_b_biased = ggml_add(ctx, conv_b_truncated, bias_b_3d);
    struct ggml_tensor* x_conv_b = ggml_silu(ctx, conv_b_biased);
    
    /* Step 11: 反向x_proj投影和dt_b/B_b/C_b计算 */
    struct ggml_tensor* x_conv_b_permuted = ggml_permute(ctx, x_conv_b, 1, 0, 2, 3);
    struct ggml_tensor* x_conv_b_2d = ggml_reshape_2d(ctx, ggml_cont(ctx, x_conv_b_permuted), d_inner, seqlen * batch);
    
    struct ggml_tensor* x_dbl_b = ggml_mul_mat(ctx, x_proj_b_weight, x_conv_b_2d);
    
    struct ggml_tensor* dt_b_raw_view = ggml_view_2d(ctx, x_dbl_b, dt_rank, seq_batch_len,
                                                      x_dbl_b->nb[1], 0);
    struct ggml_tensor* dt_b_raw = ggml_cont(ctx, dt_b_raw_view);
    
    struct ggml_tensor* B_b_raw_view = ggml_view_2d(ctx, x_dbl_b, d_state, seq_batch_len,
                                                     x_dbl_b->nb[1], dt_rank * sizeof(float));
    struct ggml_tensor* B_b_raw = ggml_cont(ctx, B_b_raw_view);
    
    struct ggml_tensor* C_b_raw_view = ggml_view_2d(ctx, x_dbl_b, d_state, seq_batch_len,
                                                     x_dbl_b->nb[1], (dt_rank + d_state) * sizeof(float));
    struct ggml_tensor* C_b_raw = ggml_cont(ctx, C_b_raw_view);
    
    struct ggml_tensor* dt_b_projected = ggml_mul_mat(ctx, dt_proj_b_weight, dt_b_raw);
    
    struct ggml_tensor* dt_b_3d_tmp = ggml_reshape_3d(ctx, dt_b_projected, d_inner, seqlen, batch);
    struct ggml_tensor* dt_b = ggml_permute(ctx, dt_b_3d_tmp, 1, 0, 2, 3);
    dt_b = ggml_cont(ctx, dt_b);
    
    struct ggml_tensor* B_b_3d_tmp = ggml_reshape_3d(ctx, B_b_raw, d_state, seqlen, batch);
    struct ggml_tensor* B_b = ggml_permute(ctx, B_b_3d_tmp, 1, 0, 2, 3);
    B_b = ggml_cont(ctx, B_b);
    
    struct ggml_tensor* C_b_3d_tmp = ggml_reshape_3d(ctx, C_b_raw, d_state, seqlen, batch);
    struct ggml_tensor* C_b = ggml_permute(ctx, C_b_3d_tmp, 1, 0, 2, 3);
    C_b = ggml_cont(ctx, C_b);
    
    /* Step 12: 反向Selective Scan */
    struct ggml_tensor* u_b_ssm = ggml_permute(ctx, x_conv_b, 1, 0, 2, 3);
    u_b_ssm = ggml_cont(ctx, u_b_ssm);
    
    struct ggml_tensor* delta_b_ssm = ggml_permute(ctx, dt_b, 1, 0, 2, 3);
    delta_b_ssm = ggml_cont(ctx, delta_b_ssm);
    
    struct ggml_tensor* B_b_ssm = ggml_permute(ctx, B_b, 1, 0, 2, 3);
    B_b_ssm = ggml_cont(ctx, B_b_ssm);
    
    struct ggml_tensor* C_b_ssm = ggml_permute(ctx, C_b, 1, 0, 2, 3);
    C_b_ssm = ggml_cont(ctx, C_b_ssm);
    
    struct ggml_tensor* z_b_ssm = ggml_reshape_3d(ctx, z_b, d_inner, seqlen, batch);
    
    struct ggml_tensor* y_b_ssm = ggml_selective_scan(
        ctx, u_b_ssm, delta_b_ssm, A_b, B_b_ssm, C_b_ssm,
        D_b, z_b_ssm, dt_proj_b_bias, true
    );
    
    struct ggml_tensor* y_b = ggml_permute(ctx, y_b_ssm, 1, 0, 2, 3);
    y_b = ggml_cont(ctx, y_b);
    
    /* Step 13: y_b.flip([-1]) - 翻转回来 */
    struct ggml_tensor* y_b_flipped = ggml_flip_last_dim(ctx, y_b);
    
    /* Step 14: 合并正向和反向结果 */
    struct ggml_tensor* y_sum = ggml_add(ctx, y, y_b_flipped);
    struct ggml_tensor* y_combined;
    
    if (if_divide_out) {
        y_combined = ggml_scale(ctx, y_sum, 0.5f);
    } else {
        y_combined = y_sum;
    }
    
    /* Step 15: out_proj - 最终输出投影 */
    int64_t d_model = out_proj_weight->ne[1];
    
    struct ggml_tensor* y_comb_permuted = ggml_permute(ctx, y_combined, 1, 0, 2, 3);
    struct ggml_tensor* y_comb_2d = ggml_reshape_2d(ctx, ggml_cont(ctx, y_comb_permuted), d_inner, seqlen * batch);
    
    struct ggml_tensor* out_2d = ggml_mul_mat(ctx, out_proj_weight, y_comb_2d);
    
    struct ggml_tensor* out_3d = ggml_reshape_3d(ctx, out_2d, d_model, seqlen, batch);
    struct ggml_tensor* out = ggml_permute(ctx, out_3d, 1, 0, 2, 3);
    out = ggml_cont(ctx, out);
    
    return out;
}
