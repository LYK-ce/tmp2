/*
 * Presented by KeJi
 * Date: 2026-01-05
 * Vision Mamba Output - 按照Vim Tiny配置读取权重并测试推理时间
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "Src/vision_mamba.h"
#include "Src/selective_scan.h"
#include "ggml.h"
#include "ggml-cpu.h"

/* Vim Tiny 配置参数 */
#define BATCH_SIZE  1
#define SEQ_LEN     197     /* vim tiny: 196 patches + 1 cls token */
#define D_MODEL     192     /* vim tiny embed_dim */
#define D_INNER     384     /* d_model * expand (192 * 2) */
#define D_INNER_X2  768     /* d_inner * 2 */
#define D_STATE     16
#define D_CONV      4       /* 卷积核大小 */
#define DT_RANK     12      /* dt的秩: ceil(d_model/16) = ceil(192/16) = 12 */
#define IF_DIVIDE_OUT true  /* bimamba_type=v2配置 */

/* 性能测试配置 */
#define WARMUP_RUNS 3       /* 预热次数 */
#define BENCHMARK_RUNS 10   /* 性能测试次数 */

/* 数据文件路径 */
#define DATA_DIR            "mamba_data/"
#define INPUT_FILE          DATA_DIR "input.bin"
#define WEIGHT_FILE         DATA_DIR "in_proj_weight.bin"
#define A_LOG_FILE          DATA_DIR "A_log.bin"
#define A_B_LOG_FILE        DATA_DIR "A_b_log.bin"
/* 正向参数 */
#define CONV1D_WEIGHT_FILE  DATA_DIR "conv1d_weight.bin"
#define CONV1D_BIAS_FILE    DATA_DIR "conv1d_bias.bin"
#define X_PROJ_WEIGHT_FILE  DATA_DIR "x_proj_weight.bin"
#define DT_PROJ_WEIGHT_FILE DATA_DIR "dt_proj_weight.bin"
#define DT_PROJ_BIAS_FILE   DATA_DIR "dt_proj_bias.bin"
#define D_FILE              DATA_DIR "D.bin"
/* 反向参数 (bimamba_type=v2) */
#define CONV1D_B_WEIGHT_FILE  DATA_DIR "conv1d_b_weight.bin"
#define CONV1D_B_BIAS_FILE    DATA_DIR "conv1d_b_bias.bin"
#define X_PROJ_B_WEIGHT_FILE  DATA_DIR "x_proj_b_weight.bin"
#define DT_PROJ_B_WEIGHT_FILE DATA_DIR "dt_proj_b_weight.bin"
#define DT_PROJ_B_BIAS_FILE   DATA_DIR "dt_proj_b_bias.bin"
#define D_B_FILE              DATA_DIR "D_b.bin"
/* 输出投影 */
#define OUT_PROJ_WEIGHT_FILE DATA_DIR "out_proj_weight.bin"
/* 输出文件 */
#define OUTPUT_FILE         DATA_DIR "vision_mamba_out.bin"

int main(int argc, char* argv[]) {
    (void)argc;
    (void)argv;
    
    printf("=== Vision Mamba Output (Vim Tiny Config) ===\n\n");
    
    ggml_time_init();
    
    /* 计算数据大小 */
    int input_size = BATCH_SIZE * SEQ_LEN * D_MODEL;
    int weight_size = D_INNER_X2 * D_MODEL;
    int A_size = D_INNER * D_STATE;
    int conv1d_weight_size = D_INNER * D_CONV;
    int conv1d_bias_size = D_INNER;
    int x_proj_weight_size = (DT_RANK + D_STATE * 2) * D_INNER;
    int dt_proj_weight_size = D_INNER * DT_RANK;
    int dt_proj_bias_size = D_INNER;
    int D_size = D_INNER;
    int out_proj_weight_size = D_MODEL * D_INNER;
    int out_output_size = BATCH_SIZE * SEQ_LEN * D_MODEL;
    int conv_output_len = SEQ_LEN + D_CONV - 1;
    
    printf("Configuration (Vim Tiny):\n");
    printf("  batch_size: %d\n", BATCH_SIZE);
    printf("  seq_len: %d\n", SEQ_LEN);
    printf("  d_model: %d\n", D_MODEL);
    printf("  d_inner: %d\n", D_INNER);
    printf("  d_state: %d\n", D_STATE);
    printf("  d_conv: %d\n", D_CONV);
    printf("  dt_rank: %d\n", DT_RANK);
    printf("  if_divide_out: %s\n", IF_DIVIDE_OUT ? "true" : "false");
    printf("  conv_output_len: %d\n\n", conv_output_len);
    
    /* 加载正向数据 */
    printf("Loading weights...\n");
    float* input = Load_Float_Bin(INPUT_FILE, input_size);
    float* weight = Load_Float_Bin(WEIGHT_FILE, weight_size);
    float* A_log_data = Load_Float_Bin(A_LOG_FILE, A_size);
    float* A_b_log_data = Load_Float_Bin(A_B_LOG_FILE, A_size);
    float* conv1d_weight_data = Load_Float_Bin(CONV1D_WEIGHT_FILE, conv1d_weight_size);
    float* conv1d_bias_data = Load_Float_Bin(CONV1D_BIAS_FILE, conv1d_bias_size);
    float* x_proj_weight_data = Load_Float_Bin(X_PROJ_WEIGHT_FILE, x_proj_weight_size);
    float* dt_proj_weight_data = Load_Float_Bin(DT_PROJ_WEIGHT_FILE, dt_proj_weight_size);
    float* dt_proj_bias_data = Load_Float_Bin(DT_PROJ_BIAS_FILE, dt_proj_bias_size);
    float* D_data = Load_Float_Bin(D_FILE, D_size);
    float* out_proj_weight_data = Load_Float_Bin(OUT_PROJ_WEIGHT_FILE, out_proj_weight_size);
    
    /* 加载反向数据 */
    float* conv1d_b_weight_data = Load_Float_Bin(CONV1D_B_WEIGHT_FILE, conv1d_weight_size);
    float* conv1d_b_bias_data = Load_Float_Bin(CONV1D_B_BIAS_FILE, conv1d_bias_size);
    float* x_proj_b_weight_data = Load_Float_Bin(X_PROJ_B_WEIGHT_FILE, x_proj_weight_size);
    float* dt_proj_b_weight_data = Load_Float_Bin(DT_PROJ_B_WEIGHT_FILE, dt_proj_weight_size);
    float* dt_proj_b_bias_data = Load_Float_Bin(DT_PROJ_B_BIAS_FILE, dt_proj_bias_size);
    float* D_b_data = Load_Float_Bin(D_B_FILE, D_size);
    
    if (!input || !weight || !A_log_data || !A_b_log_data || !conv1d_weight_data ||
        !conv1d_bias_data || !x_proj_weight_data || !dt_proj_weight_data ||
        !dt_proj_bias_data || !D_data || !out_proj_weight_data) {
        fprintf(stderr, "Failed to load forward parameters\n");
        return 1;
    }
    
    if (!conv1d_b_weight_data || !conv1d_b_bias_data || !x_proj_b_weight_data ||
        !dt_proj_b_weight_data || !dt_proj_b_bias_data || !D_b_data) {
        fprintf(stderr, "Failed to load backward parameters\n");
        return 1;
    }
    
    printf("All weights loaded successfully.\n\n");
    
    /* 计算所需内存大小 - 增加余量确保足够 */
    size_t ctx_size = 0;
    ctx_size += D_CONV * 1 * D_INNER * ggml_type_size(GGML_TYPE_F16) * 2;
    ctx_size += input_size * sizeof(float);
    ctx_size += weight_size * sizeof(float);
    ctx_size += A_size * sizeof(float) * 4;
    ctx_size += BATCH_SIZE * SEQ_LEN * D_INNER_X2 * sizeof(float) * 4;
    ctx_size += BATCH_SIZE * SEQ_LEN * D_INNER * sizeof(float) * 32;  /* 增加 */
    ctx_size += conv_output_len * D_INNER * BATCH_SIZE * sizeof(float) * 8;  /* 增加 */
    ctx_size += conv1d_bias_size * sizeof(float) * 4;
    ctx_size += x_proj_weight_size * sizeof(float) * 4;
    ctx_size += dt_proj_weight_size * sizeof(float) * 4;
    ctx_size += dt_proj_bias_size * sizeof(float) * 4;
    ctx_size += D_size * sizeof(float) * 4;
    ctx_size += out_proj_weight_size * sizeof(float) * 2;
    ctx_size += out_output_size * sizeof(float) * 4;
    ctx_size += (DT_RANK + D_STATE * 2) * SEQ_LEN * BATCH_SIZE * sizeof(float) * 4;
    ctx_size += D_STATE * D_INNER * BATCH_SIZE * sizeof(float) * 8;
    ctx_size += D_INNER * SEQ_LEN * BATCH_SIZE * sizeof(float) * 16;
    ctx_size += 300 * ggml_tensor_overhead();  /* 增加 */
    ctx_size += ggml_graph_overhead();
    ctx_size += 4194304;  /* 4MB extra */
    
    struct ggml_init_params params = {
        .mem_size   = ctx_size,
        .mem_buffer = NULL,
        .no_alloc   = false,
    };
    
    /* ============================================ */
    /* 第一次推理 - 生成输出                         */
    /* ============================================ */
    printf("=== Running inference and saving output ===\n");
    
    struct ggml_context* ctx = ggml_init(params);
    if (!ctx) {
        fprintf(stderr, "Failed to initialize GGML context\n");
        return 1;
    }
    
    /* 创建张量 */
    struct ggml_tensor* input_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                                          D_MODEL, SEQ_LEN * BATCH_SIZE);
    memcpy(input_tensor->data, input, input_size * sizeof(float));
    
    struct ggml_tensor* weight_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                                           D_MODEL, D_INNER_X2);
    memcpy(weight_tensor->data, weight, weight_size * sizeof(float));
    
    struct ggml_tensor* A_log_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                                          D_STATE, D_INNER);
    memcpy(A_log_tensor->data, A_log_data, A_size * sizeof(float));
    
    struct ggml_tensor* A_b_log_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                                            D_STATE, D_INNER);
    memcpy(A_b_log_tensor->data, A_b_log_data, A_size * sizeof(float));
    
    /* 创建conv1d权重张量 (F16) */
    struct ggml_tensor* conv1d_weight_f16 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D_CONV, 1, D_INNER);
    float* weight_f32_tmp = (float*)malloc(conv1d_weight_size * sizeof(float));
    for (int c = 0; c < D_INNER; c++) {
        for (int k = 0; k < D_CONV; k++) {
            weight_f32_tmp[k + c * D_CONV] = conv1d_weight_data[c * D_CONV + k];
        }
    }
    ggml_fp32_to_fp16_row(weight_f32_tmp, (ggml_fp16_t*)conv1d_weight_f16->data, conv1d_weight_size);
    
    struct ggml_tensor* conv1d_b_weight_f16 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D_CONV, 1, D_INNER);
    for (int c = 0; c < D_INNER; c++) {
        for (int k = 0; k < D_CONV; k++) {
            weight_f32_tmp[k + c * D_CONV] = conv1d_b_weight_data[c * D_CONV + k];
        }
    }
    ggml_fp32_to_fp16_row(weight_f32_tmp, (ggml_fp16_t*)conv1d_b_weight_f16->data, conv1d_weight_size);
    free(weight_f32_tmp);
    
    struct ggml_tensor* conv1d_bias_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D_INNER);
    memcpy(conv1d_bias_tensor->data, conv1d_bias_data, conv1d_bias_size * sizeof(float));
    
    struct ggml_tensor* conv1d_b_bias_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D_INNER);
    memcpy(conv1d_b_bias_tensor->data, conv1d_b_bias_data, conv1d_bias_size * sizeof(float));
    
    struct ggml_tensor* x_proj_weight_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                                                   D_INNER, DT_RANK + D_STATE * 2);
    memcpy(x_proj_weight_tensor->data, x_proj_weight_data, x_proj_weight_size * sizeof(float));
    
    struct ggml_tensor* x_proj_b_weight_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                                                     D_INNER, DT_RANK + D_STATE * 2);
    memcpy(x_proj_b_weight_tensor->data, x_proj_b_weight_data, x_proj_weight_size * sizeof(float));
    
    struct ggml_tensor* dt_proj_weight_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                                                    DT_RANK, D_INNER);
    memcpy(dt_proj_weight_tensor->data, dt_proj_weight_data, dt_proj_weight_size * sizeof(float));
    
    struct ggml_tensor* dt_proj_bias_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D_INNER);
    memcpy(dt_proj_bias_tensor->data, dt_proj_bias_data, dt_proj_bias_size * sizeof(float));
    
    struct ggml_tensor* dt_proj_b_weight_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                                                      DT_RANK, D_INNER);
    memcpy(dt_proj_b_weight_tensor->data, dt_proj_b_weight_data, dt_proj_weight_size * sizeof(float));
    
    struct ggml_tensor* dt_proj_b_bias_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D_INNER);
    memcpy(dt_proj_b_bias_tensor->data, dt_proj_b_bias_data, dt_proj_bias_size * sizeof(float));
    
    struct ggml_tensor* D_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D_INNER);
    memcpy(D_tensor->data, D_data, D_size * sizeof(float));
    
    struct ggml_tensor* D_b_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D_INNER);
    memcpy(D_b_tensor->data, D_b_data, D_size * sizeof(float));
    
    struct ggml_tensor* out_proj_weight_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,
                                                                     D_INNER, D_MODEL);
    memcpy(out_proj_weight_tensor->data, out_proj_weight_data, out_proj_weight_size * sizeof(float));
    
    /* 执行Vision Mamba */
    ggml_selective_scan_reset_pool();
    
    struct ggml_tensor* out = Vision_Mamba_Bidirectional(
        ctx, input_tensor, weight_tensor,
        A_log_tensor, A_b_log_tensor,
        conv1d_weight_f16, conv1d_bias_tensor,
        conv1d_b_weight_f16, conv1d_b_bias_tensor,
        x_proj_weight_tensor, x_proj_b_weight_tensor,
        dt_proj_weight_tensor, dt_proj_bias_tensor,
        dt_proj_b_weight_tensor, dt_proj_b_bias_tensor,
        D_tensor, D_b_tensor,
        out_proj_weight_tensor,
        D_CONV, SEQ_LEN, DT_RANK, D_STATE,
        IF_DIVIDE_OUT
    );
    
    /* 创建计算图 */
    struct ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);
    
    /* 获取并保存输出 */
    float* out_data = (float*)out->data;
    
    /* 转换GGML布局到行优先 */
    float* out_row_major = (float*)malloc(out_output_size * sizeof(float));
    for (int n = 0; n < BATCH_SIZE; n++) {
        for (int t = 0; t < SEQ_LEN; t++) {
            for (int c = 0; c < D_MODEL; c++) {
                int ggml_idx = t + c * SEQ_LEN + n * SEQ_LEN * D_MODEL;
                int pt_idx = (n * SEQ_LEN + t) * D_MODEL + c;
                out_row_major[pt_idx] = out_data[ggml_idx];
            }
        }
    }
    
    /* 打印输出的前几个值 */
    printf("\nOutput shape: (%d, %d, %d)\n", BATCH_SIZE, SEQ_LEN, D_MODEL);
    printf("Output (first 2 positions):\n");
    for (int s = 0; s < 2; s++) {
        printf("  [%d]: ", s);
        for (int i = 0; i < D_MODEL && i < 8; i++) {
            printf("%.4f ", out_row_major[s * D_MODEL + i]);
        }
        printf("...\n");
    }
    
    /* 保存输出 */
    Save_Float_Bin(OUTPUT_FILE, out_row_major, out_output_size);
    printf("\nOutput saved to %s\n", OUTPUT_FILE);
    
    free(out_row_major);
    ggml_free(ctx);
    
    /* ============================================ */
    /* 性能测试                                      */
    /* ============================================ */
    printf("\n=== Performance Benchmark ===\n");
    printf("  Warmup runs: %d, Benchmark runs: %d\n\n", WARMUP_RUNS, BENCHMARK_RUNS);
    
    /* 预热阶段 */
    printf("Warming up...\n");
    for (int warm_i = 0; warm_i < WARMUP_RUNS; warm_i++) {
        struct ggml_context* bench_ctx = ggml_init(params);
        if (!bench_ctx) continue;
        
        /* 快速创建张量 */
        struct ggml_tensor* b_input = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_MODEL, SEQ_LEN * BATCH_SIZE);
        memcpy(b_input->data, input, input_size * sizeof(float));
        
        struct ggml_tensor* b_weight = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_MODEL, D_INNER_X2);
        memcpy(b_weight->data, weight, weight_size * sizeof(float));
        
        struct ggml_tensor* b_A_log = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_STATE, D_INNER);
        memcpy(b_A_log->data, A_log_data, A_size * sizeof(float));
        
        struct ggml_tensor* b_A_b_log = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_STATE, D_INNER);
        memcpy(b_A_b_log->data, A_b_log_data, A_size * sizeof(float));
        
        struct ggml_tensor* b_conv1d_w = ggml_new_tensor_3d(bench_ctx, GGML_TYPE_F16, D_CONV, 1, D_INNER);
        float* w_tmp = (float*)malloc(conv1d_weight_size * sizeof(float));
        for (int c = 0; c < D_INNER; c++) {
            for (int k = 0; k < D_CONV; k++) {
                w_tmp[k + c * D_CONV] = conv1d_weight_data[c * D_CONV + k];
            }
        }
        ggml_fp32_to_fp16_row(w_tmp, (ggml_fp16_t*)b_conv1d_w->data, conv1d_weight_size);
        
        struct ggml_tensor* b_conv1d_b_w = ggml_new_tensor_3d(bench_ctx, GGML_TYPE_F16, D_CONV, 1, D_INNER);
        for (int c = 0; c < D_INNER; c++) {
            for (int k = 0; k < D_CONV; k++) {
                w_tmp[k + c * D_CONV] = conv1d_b_weight_data[c * D_CONV + k];
            }
        }
        ggml_fp32_to_fp16_row(w_tmp, (ggml_fp16_t*)b_conv1d_b_w->data, conv1d_weight_size);
        free(w_tmp);
        
        struct ggml_tensor* b_conv1d_bias = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_conv1d_bias->data, conv1d_bias_data, conv1d_bias_size * sizeof(float));
        
        struct ggml_tensor* b_conv1d_b_bias = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_conv1d_b_bias->data, conv1d_b_bias_data, conv1d_bias_size * sizeof(float));
        
        struct ggml_tensor* b_x_proj_w = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_INNER, DT_RANK + D_STATE * 2);
        memcpy(b_x_proj_w->data, x_proj_weight_data, x_proj_weight_size * sizeof(float));
        
        struct ggml_tensor* b_x_proj_b_w = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_INNER, DT_RANK + D_STATE * 2);
        memcpy(b_x_proj_b_w->data, x_proj_b_weight_data, x_proj_weight_size * sizeof(float));
        
        struct ggml_tensor* b_dt_proj_w = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, DT_RANK, D_INNER);
        memcpy(b_dt_proj_w->data, dt_proj_weight_data, dt_proj_weight_size * sizeof(float));
        
        struct ggml_tensor* b_dt_proj_bias = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_dt_proj_bias->data, dt_proj_bias_data, dt_proj_bias_size * sizeof(float));
        
        struct ggml_tensor* b_dt_proj_b_w = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, DT_RANK, D_INNER);
        memcpy(b_dt_proj_b_w->data, dt_proj_b_weight_data, dt_proj_weight_size * sizeof(float));
        
        struct ggml_tensor* b_dt_proj_b_bias = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_dt_proj_b_bias->data, dt_proj_b_bias_data, dt_proj_bias_size * sizeof(float));
        
        struct ggml_tensor* b_D = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_D->data, D_data, D_size * sizeof(float));
        
        struct ggml_tensor* b_D_b = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_D_b->data, D_b_data, D_size * sizeof(float));
        
        struct ggml_tensor* b_out_proj_w = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_INNER, D_MODEL);
        memcpy(b_out_proj_w->data, out_proj_weight_data, out_proj_weight_size * sizeof(float));
        
        ggml_selective_scan_reset_pool();
        struct ggml_tensor* b_out = Vision_Mamba_Bidirectional(
            bench_ctx, b_input, b_weight,
            b_A_log, b_A_b_log,
            b_conv1d_w, b_conv1d_bias,
            b_conv1d_b_w, b_conv1d_b_bias,
            b_x_proj_w, b_x_proj_b_w,
            b_dt_proj_w, b_dt_proj_bias,
            b_dt_proj_b_w, b_dt_proj_b_bias,
            b_D, b_D_b,
            b_out_proj_w,
            D_CONV, SEQ_LEN, DT_RANK, D_STATE,
            IF_DIVIDE_OUT
        );
        
        struct ggml_cgraph* b_gf = ggml_new_graph(bench_ctx);
        ggml_build_forward_expand(b_gf, b_out);
        ggml_graph_compute_with_ctx(bench_ctx, b_gf, 1);
        
        ggml_free(bench_ctx);
    }
    printf("Warmup complete.\n\n");
    
    /* 性能测试阶段 */
    printf("Running benchmark...\n");
    double total_time_ms = 0.0;
    double times_ms[BENCHMARK_RUNS];
    
    for (int bench_i = 0; bench_i < BENCHMARK_RUNS; bench_i++) {
        struct ggml_context* bench_ctx = ggml_init(params);
        if (!bench_ctx) continue;
        
        /* 创建张量 */
        struct ggml_tensor* b_input = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_MODEL, SEQ_LEN * BATCH_SIZE);
        memcpy(b_input->data, input, input_size * sizeof(float));
        
        struct ggml_tensor* b_weight = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_MODEL, D_INNER_X2);
        memcpy(b_weight->data, weight, weight_size * sizeof(float));
        
        struct ggml_tensor* b_A_log = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_STATE, D_INNER);
        memcpy(b_A_log->data, A_log_data, A_size * sizeof(float));
        
        struct ggml_tensor* b_A_b_log = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_STATE, D_INNER);
        memcpy(b_A_b_log->data, A_b_log_data, A_size * sizeof(float));
        
        struct ggml_tensor* b_conv1d_w = ggml_new_tensor_3d(bench_ctx, GGML_TYPE_F16, D_CONV, 1, D_INNER);
        float* w_tmp = (float*)malloc(conv1d_weight_size * sizeof(float));
        for (int c = 0; c < D_INNER; c++) {
            for (int k = 0; k < D_CONV; k++) {
                w_tmp[k + c * D_CONV] = conv1d_weight_data[c * D_CONV + k];
            }
        }
        ggml_fp32_to_fp16_row(w_tmp, (ggml_fp16_t*)b_conv1d_w->data, conv1d_weight_size);
        
        struct ggml_tensor* b_conv1d_b_w = ggml_new_tensor_3d(bench_ctx, GGML_TYPE_F16, D_CONV, 1, D_INNER);
        for (int c = 0; c < D_INNER; c++) {
            for (int k = 0; k < D_CONV; k++) {
                w_tmp[k + c * D_CONV] = conv1d_b_weight_data[c * D_CONV + k];
            }
        }
        ggml_fp32_to_fp16_row(w_tmp, (ggml_fp16_t*)b_conv1d_b_w->data, conv1d_weight_size);
        free(w_tmp);
        
        struct ggml_tensor* b_conv1d_bias = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_conv1d_bias->data, conv1d_bias_data, conv1d_bias_size * sizeof(float));
        
        struct ggml_tensor* b_conv1d_b_bias = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_conv1d_b_bias->data, conv1d_b_bias_data, conv1d_bias_size * sizeof(float));
        
        struct ggml_tensor* b_x_proj_w = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_INNER, DT_RANK + D_STATE * 2);
        memcpy(b_x_proj_w->data, x_proj_weight_data, x_proj_weight_size * sizeof(float));
        
        struct ggml_tensor* b_x_proj_b_w = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_INNER, DT_RANK + D_STATE * 2);
        memcpy(b_x_proj_b_w->data, x_proj_b_weight_data, x_proj_weight_size * sizeof(float));
        
        struct ggml_tensor* b_dt_proj_w = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, DT_RANK, D_INNER);
        memcpy(b_dt_proj_w->data, dt_proj_weight_data, dt_proj_weight_size * sizeof(float));
        
        struct ggml_tensor* b_dt_proj_bias = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_dt_proj_bias->data, dt_proj_bias_data, dt_proj_bias_size * sizeof(float));
        
        struct ggml_tensor* b_dt_proj_b_w = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, DT_RANK, D_INNER);
        memcpy(b_dt_proj_b_w->data, dt_proj_b_weight_data, dt_proj_weight_size * sizeof(float));
        
        struct ggml_tensor* b_dt_proj_b_bias = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_dt_proj_b_bias->data, dt_proj_b_bias_data, dt_proj_bias_size * sizeof(float));
        
        struct ggml_tensor* b_D = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_D->data, D_data, D_size * sizeof(float));
        
        struct ggml_tensor* b_D_b = ggml_new_tensor_1d(bench_ctx, GGML_TYPE_F32, D_INNER);
        memcpy(b_D_b->data, D_b_data, D_size * sizeof(float));
        
        struct ggml_tensor* b_out_proj_w = ggml_new_tensor_2d(bench_ctx, GGML_TYPE_F32, D_INNER, D_MODEL);
        memcpy(b_out_proj_w->data, out_proj_weight_data, out_proj_weight_size * sizeof(float));
        
        /* 计时开始 */
        int64_t t_start = ggml_time_us();
        
        ggml_selective_scan_reset_pool();
        struct ggml_tensor* b_out = Vision_Mamba_Bidirectional(
            bench_ctx, b_input, b_weight,
            b_A_log, b_A_b_log,
            b_conv1d_w, b_conv1d_bias,
            b_conv1d_b_w, b_conv1d_b_bias,
            b_x_proj_w, b_x_proj_b_w,
            b_dt_proj_w, b_dt_proj_bias,
            b_dt_proj_b_w, b_dt_proj_b_bias,
            b_D, b_D_b,
            b_out_proj_w,
            D_CONV, SEQ_LEN, DT_RANK, D_STATE,
            IF_DIVIDE_OUT
        );
        
        struct ggml_cgraph* b_gf = ggml_new_graph(bench_ctx);
        ggml_build_forward_expand(b_gf, b_out);
        ggml_graph_compute_with_ctx(bench_ctx, b_gf, 1);
        
        /* 计时结束 */
        int64_t t_end = ggml_time_us();
        double elapsed_ms = (t_end - t_start) / 1000.0;
        times_ms[bench_i] = elapsed_ms;
        total_time_ms += elapsed_ms;
        
        ggml_free(bench_ctx);
        printf("  Run %2d: %.3f ms\n", bench_i + 1, elapsed_ms);
    }
    
    /* 计算统计数据 */
    double avg_time_ms = total_time_ms / BENCHMARK_RUNS;
    double min_time_ms = times_ms[0];
    double max_time_ms = times_ms[0];
    for (int i = 1; i < BENCHMARK_RUNS; i++) {
        if (times_ms[i] < min_time_ms) min_time_ms = times_ms[i];
        if (times_ms[i] > max_time_ms) max_time_ms = times_ms[i];
    }
    
    printf("\n=== Benchmark Results ===\n");
    printf("  Total runs:    %d\n", BENCHMARK_RUNS);
    printf("  Average time:  %.3f ms\n", avg_time_ms);
    printf("  Min time:      %.3f ms\n", min_time_ms);
    printf("  Max time:      %.3f ms\n", max_time_ms);
    printf("  Throughput:    %.2f inferences/sec\n", 1000.0 / avg_time_ms);
    
    /* 清理数据 */
    free(input);
    free(weight);
    free(A_log_data);
    free(A_b_log_data);
    free(conv1d_weight_data);
    free(conv1d_bias_data);
    free(x_proj_weight_data);
    free(dt_proj_weight_data);
    free(dt_proj_bias_data);
    free(D_data);
    free(out_proj_weight_data);
    free(conv1d_b_weight_data);
    free(conv1d_b_bias_data);
    free(x_proj_b_weight_data);
    free(dt_proj_b_weight_data);
    free(dt_proj_b_bias_data);
    free(D_b_data);
    
    printf("\n=== Vision Mamba Output Complete ===\n");
    return 0;
}
