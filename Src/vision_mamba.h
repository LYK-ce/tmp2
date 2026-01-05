/*
 * Presented by KeJi
 * Date: 2026-01-05
 * Vision Mamba CPU Implementation - Header (GGML)
 * 支持双向selective scan (bimamba_type=v2)
 * 简化版本：只返回最终输出tensor
 */

#ifndef VISION_MAMBA_H
#define VISION_MAMBA_H

#include "ggml.h"
#include <stddef.h>
#include <stdbool.h>

/**
 * Vision_Mamba - Vision Mamba前向传播 (单向)
 * @ctx: GGML上下文
 * @input: 输入张量 (d_model, seq_len, batch) - GGML列优先
 * @in_proj_weight: 输入投影权重 (d_model, d_inner*2) - GGML列优先
 * @A_log: A_log张量 (d_inner, d_state)
 * @A_b_log: A_b_log张量 (d_inner, d_state) - bimamba反向
 * @conv1d_weight: conv1d权重 (d_conv, d_inner) - depthwise conv
 * @conv1d_bias: conv1d偏置 (d_inner,)
 * @x_proj_weight: x_proj权重 (d_inner, dt_rank+d_state*2)
 * @dt_proj_weight: dt_proj权重 (dt_rank, d_inner)
 * @dt_proj_bias: dt_proj偏置 (d_inner,)
 * @D: D参数 (d_inner,) - skip连接
 * @out_proj_weight: out_proj权重 (d_inner, d_model)
 * @d_conv: 卷积核大小
 * @seqlen: 序列长度
 * @dt_rank: dt的秩
 * @d_state: SSM状态维度
 * @return: 最终输出张量 (seqlen, d_model, batch)
 */
struct ggml_tensor* Vision_Mamba(
    struct ggml_context* ctx,
    struct ggml_tensor* input,
    struct ggml_tensor* in_proj_weight,
    struct ggml_tensor* A_log,
    struct ggml_tensor* A_b_log,
    struct ggml_tensor* conv1d_weight,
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
);

/**
 * Vision_Mamba_Bidirectional - Vision Mamba双向前向传播 (bimamba_type=v2)
 * @ctx: GGML上下文
 * @input: 输入张量 (d_model, seq_len, batch) - GGML列优先
 * @in_proj_weight: 输入投影权重 (d_model, d_inner*2)
 * @A_log: A_log张量 (d_inner, d_state)
 * @A_b_log: A_b_log张量 (d_inner, d_state) - 反向A
 * @conv1d_weight: 正向conv1d权重 (d_conv, 1, d_inner) - F16
 * @conv1d_bias: 正向conv1d偏置 (d_inner,)
 * @conv1d_b_weight: 反向conv1d权重 (d_conv, 1, d_inner) - F16
 * @conv1d_b_bias: 反向conv1d偏置 (d_inner,)
 * @x_proj_weight: 正向x_proj权重 (d_inner, dt_rank+d_state*2)
 * @x_proj_b_weight: 反向x_proj权重 (d_inner, dt_rank+d_state*2)
 * @dt_proj_weight: 正向dt_proj权重 (dt_rank, d_inner)
 * @dt_proj_bias: 正向dt_proj偏置 (d_inner,)
 * @dt_proj_b_weight: 反向dt_proj权重 (dt_rank, d_inner)
 * @dt_proj_b_bias: 反向dt_proj偏置 (d_inner,)
 * @D: 正向D参数 (d_inner,)
 * @D_b: 反向D参数 (d_inner,)
 * @out_proj_weight: out_proj权重 (d_inner, d_model)
 * @d_conv: 卷积核大小
 * @seqlen: 序列长度
 * @dt_rank: dt的秩
 * @d_state: SSM状态维度
 * @if_divide_out: 是否对结果平均 (true: (y+y_b)/2, false: y+y_b)
 * @return: 最终输出张量 (seqlen, d_model, batch)
 */
struct ggml_tensor* Vision_Mamba_Bidirectional(
    struct ggml_context* ctx,
    struct ggml_tensor* input,
    struct ggml_tensor* in_proj_weight,
    struct ggml_tensor* A_log,
    struct ggml_tensor* A_b_log,
    struct ggml_tensor* conv1d_weight,
    struct ggml_tensor* conv1d_bias,
    struct ggml_tensor* conv1d_b_weight,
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
);

/**
 * Load_Float_Bin - 从二进制文件加载float数组
 * @filename: 文件路径
 * @size: 元素数量
 * @return: 分配并加载的数组指针（调用者负责释放）
 */
float* Load_Float_Bin(const char* filename, int size);

/**
 * Save_Float_Bin - 保存float数组到二进制文件
 * @filename: 文件路径
 * @data: 数据指针
 * @size: 元素数量
 * @return: 0成功，-1失败
 */
int Save_Float_Bin(const char* filename, const float* data, int size);

/**
 * Print_Tensor_3D - 打印3D张量
 * @data: 数据指针
 * @d0: 第一维大小
 * @d1: 第二维大小
 * @d2: 第三维大小
 * @name: 张量名称
 */
void Print_Tensor_3D(const float* data, int d0, int d1, int d2, const char* name);

/**
 * Print_Tensor_2D - 打印2D张量
 * @data: 数据指针
 * @d0: 第一维大小
 * @d1: 第二维大小
 * @name: 张量名称
 */
void Print_Tensor_2D(const float* data, int d0, int d1, const char* name);

/**
 * ggml_flip_last_dim - 沿最后一个维度翻转张量
 * @ctx: GGML上下文
 * @tensor: 输入张量 (可以是2D或3D)
 * @return: 翻转后的新张量
 *
 * 实现 tensor.flip([-1]) 功能
 * 对于3D张量 {d0, d1, d2}: 沿d0维度翻转
 * 对于2D张量 {d0, d1}: 沿d0维度翻转
 */
struct ggml_tensor* ggml_flip_last_dim(
    struct ggml_context* ctx,
    struct ggml_tensor* tensor
);

#endif /* VISION_MAMBA_H */
