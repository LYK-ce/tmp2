/*
 * Presented by KeJi
 * Date: 2026-01-04
 * Selective Scan Implementation using ggml_map_custom1
 * 参考: /data1/lyk/Model/Vim-main/Src/selective_scan.c
 */

#ifndef SELECTIVE_SCAN_H
#define SELECTIVE_SCAN_H

#include "ggml.h"
#include <stdbool.h>

/**
 * ggml_selective_scan_reset_pool - 重置参数池
 * 在每次计算图构建前调用
 */
void ggml_selective_scan_reset_pool(void);

/**
 * ggml_selective_scan - Selective Scan 算子 (使用 ggml_map_custom1)
 * 
 * 核心算法:
 *   dt_soft = softplus(delta + delta_bias)
 *   for each time step:
 *       dA = exp(dt_soft * A)
 *       x_dt = u * dt_soft
 *       state = state * dA + B * x_dt
 *       y = sum(state * C)
 *   out = y + u * D
 *   out = out * silu(z)
 *
 * 输入张量布局 (GGML列优先):
 * - u: {d_inner, seqlen, batch} 或 {seqlen, d_inner, batch}
 * - delta: 同u
 * - A: {d_state, d_inner} 负值
 * - B: {d_state, seqlen, batch}
 * - C: {d_state, seqlen, batch}
 * - D: {d_inner} 可选
 * - z: {d_inner, seqlen, batch} 可选
 * - delta_bias: {d_inner} 可选
 *
 * @ctx: GGML上下文
 * @u: 输入张量
 * @delta: 时间步长
 * @A: A矩阵 (已为负值)
 * @B: B矩阵
 * @C: C矩阵
 * @D: D参数 (可选，NULL则不使用)
 * @z: 门控z (可选，NULL则不使用)
 * @delta_bias: delta偏置 (可选，NULL则不使用)
 * @delta_softplus: 是否对delta应用softplus
 * @return: 输出张量，与u形状相同
 */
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
);

#endif /* SELECTIVE_SCAN_H */
