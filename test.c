/*
 * Presented by KeJi
 * Date: 2026-01-05
 * Vision Mamba Test - 简化测试，验证编译是否正确
 * 主要测试功能请使用 vision_mamba_output.c
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

int main(int argc, char* argv[]) {
    (void)argc;
    (void)argv;
    
    printf("=== Vision Mamba Test (Compilation Check) ===\n\n");
    printf("This is a minimal test to verify compilation.\n");
    printf("For full testing, please use: ./vision_mamba_output\n\n");
    
    printf("Configuration (Vim Tiny):\n");
    printf("  batch_size: %d\n", BATCH_SIZE);
    printf("  seq_len: %d\n", SEQ_LEN);
    printf("  d_model: %d\n", D_MODEL);
    printf("  d_inner: %d\n", D_INNER);
    printf("  d_state: %d\n", D_STATE);
    printf("  d_conv: %d\n", D_CONV);
    printf("  dt_rank: %d\n", DT_RANK);
    printf("  if_divide_out: %s\n\n", IF_DIVIDE_OUT ? "true" : "false");
    
    /* 简单测试GGML初始化 */
    size_t ctx_size = 1024 * 1024; /* 1MB */
    struct ggml_init_params params = {
        .mem_size   = ctx_size,
        .mem_buffer = NULL,
        .no_alloc   = false,
    };
    
    struct ggml_context* ctx = ggml_init(params);
    if (!ctx) {
        fprintf(stderr, "Failed to initialize GGML context\n");
        return 1;
    }
    
    printf("GGML context initialized successfully.\n");
    printf("Vision Mamba functions available:\n");
    printf("  - Vision_Mamba()\n");
    printf("  - Vision_Mamba_Bidirectional()\n");
    printf("  - ggml_selective_scan()\n");
    printf("  - ggml_flip_last_dim()\n");
    printf("  - Load_Float_Bin()\n");
    printf("  - Save_Float_Bin()\n");
    
    ggml_free(ctx);
    
    printf("\n=== Test Complete ===\n");
    printf("Run './vision_mamba_output' for full inference and benchmark.\n");
    return 0;
}
