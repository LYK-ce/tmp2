# Vision Mamba CPU 实现 (GGML)

## 概述

本项目实现了Vision Mamba的CPU版本，使用GGML库进行计算。支持双向selective scan (bimamba_type=v2)。

**简化版本说明（v2）**：移除了中间结果输出结构体，函数直接返回最终输出tensor，代码更简洁高效。

## 快速开始

### 1. 生成测试数据
```bash
cd /data1/lyk/Model/Vim-main/Vim_CPU
conda activate vim
python vision_mamba_python.py
```

### 2. 编译
```bash
make clean && make
```

### 3. 运行推理并测试性能
```bash
./vision_mamba_output
# 或
make output
```

### 4. 验证结果
```bash
python verify.py
```

## 运行方法（详细）

### 环境要求
- Python 3.8+
- PyTorch
- einops
- numpy
- GCC (C编译器)
- GGML库 (已编译)

### 1. 生成测试数据 (Python)

```bash
cd /data1/lyk/Model/Vim-main/Vim_CPU
conda activate vim
python vision_mamba_python.py
```

这将在 `mamba_data/` 目录生成模型参数和输入输出数据。

### 2. 生成XZ投影参考输出 (Python)

```bash
python gen_xz_proj_ref.py
```

这将生成 `mamba_data/xz_proj_ref.bin` 作为C代码验证的参考。

### 3. 编译C代码 (使用GGML)

确保GGML库已编译:
```bash
# 如果尚未编译GGML
cd /data1/lyk/Model/Vim-main/ggml
mkdir -p build && cd build
cmake ..
make -j4
```

编译Vision Mamba测试程序:
```bash
cd /data1/lyk/Model/Vim-main/Vim_CPU
make clean
make
```

### 4. 运行测试

```bash
make run
# 或
./test_vision_mamba
```

### 5. 验证结果

```bash
python verify.py
```

## 项目结构

```
Vim_CPU/
├── Src/
│   ├── vision_mamba.c   # Vision Mamba GGML实现
│   └── vision_mamba.h   # 头文件
├── mamba_data/          # 测试数据目录
├── test.c               # 综合测试程序 (xz + A/A_b)
├── Makefile             # 构建脚本 (链接GGML)
├── vision_mamba_python.py  # Python参考实现
├── gen_xz_proj_ref.py   # 生成XZ投影参考
├── verify.py            # 综合验证脚本
└── README.md
```

## 输出文件

### 配置文件
- `config.txt` - 模型配置参数

### 输入输出
- `input.bin` / `input.txt` - 输入张量 (1, 8, 16)
- `output.bin` / `output.txt` - 最终输出张量 (1, 8, 16)
- `xz_proj_ref.bin` - XZ投影Python参考输出 (1, 8, 64)
- `xz_output.bin` - XZ投影C(GGML)输出 (1, 8, 64)
- `A.bin` - A矩阵Python参考输出 (32, 16)
- `A_b.bin` - A_b矩阵Python参考输出 (32, 16)
- `A_ggml.bin` - A矩阵C(GGML)输出 (32, 16)
- `A_b_ggml.bin` - A_b矩阵C(GGML)输出 (32, 16)
- `x_ref.bin` - X切分Python参考输出 (8, 32)
- `z_ref.bin` - Z切分Python参考输出 (8, 32)
- `x_ggml.bin` - X切分C(GGML)输出 (8, 32)
- `z_ggml.bin` - Z切分C(GGML)输出 (8, 32)
- `y_ref.bin` - Selective Scan Python参考输出 (8, 32)
- `y_ggml.bin` - Selective Scan C(GGML)输出 (8, 32)
- `out_ref.bin` - out_proj Python参考输出 (8, 16)
- `out_ggml.bin` - out_proj C(GGML)输出 (8, 16)

### 模型参数
| 参数名 | 形状 | 描述 |
|--------|------|------|
| in_proj_weight | (64, 16) | 输入投影权重 |
| conv1d_weight | (32, 1, 4) | 1D卷积权重 |
| conv1d_bias | (32,) | 1D卷积偏置 |
| x_proj_weight | (33, 32) | x投影权重 |
| dt_proj_weight | (32, 1) | dt投影权重 |
| dt_proj_bias | (32,) | dt投影偏置 |
| A_log | (32, 16) | A矩阵对数 |
| D | (32,) | D参数 |
| out_proj_weight | (16, 32) | 输出投影权重 |

### Bimamba V2 额外参数
| 参数名 | 形状 | 描述 |
|--------|------|------|
| A_b_log | (32, 16) | 反向A矩阵对数 |
| conv1d_b_weight | (32, 1, 4) | 反向1D卷积权重 |
| conv1d_b_bias | (32,) | 反向1D卷积偏置 |
| x_proj_b_weight | (33, 32) | 反向x投影权重 |
| dt_proj_b_weight | (32, 1) | 反向dt投影权重 |
| dt_proj_b_bias | (32,) | 反向dt投影偏置 |
| D_b | (32,) | 反向D参数 |

## 文件格式

- `.bin` - float32二进制格式，row-major顺序
- `.txt` - 文本格式，展平后的数值
- `*_shape.txt` - 张量形状信息

## Vim Tiny 配置 (测试简化版)

```
d_model = 16
d_state = 16
d_conv = 4
expand = 2
d_inner = 32
dt_rank = 1
bimamba_type = v2
if_divide_out = True
```

## XZ输入投影 (GGML实现)

XZ投影是Vision Mamba的第一步计算：
```
xz = input @ in_proj_weight.T
```

### PyTorch格式 (row-major)
- 输入: (batch, seq_len, d_model) = (1, 8, 16)
- 权重: (d_inner*2, d_model) = (64, 16)
- 输出: (batch, seq_len, d_inner*2) = (1, 8, 64)

### GGML实现 (column-major)
- input_tensor: (d_model, seq_len*batch) = (16, 8)
- weight_tensor: (d_model, d_inner*2) = (16, 64)
- output = ggml_mul_mat(weight, input) -> (64, 8)

使用 `ggml_mul_mat(A, B)` 计算 `A @ B^T`，因此 `output = weight @ input^T`。

## A/A_b矩阵计算 (GGML实现)

A矩阵用于SSM (State Space Model) 的状态转换计算：
```
A = -exp(A_log)
A_b = -exp(A_b_log)  # bimamba反向分支
```

### 计算说明
- A_log: (d_inner, d_state) = (32, 16) - 参数存储的对数形式
- A = -exp(A_log): 通过指数和取负得到实际的A矩阵
- 所有A矩阵元素均为负值，用于SSM的稳定性

### GGML实现
使用 `ggml_exp()` 和 `ggml_neg()` 两个算子：
```c
struct ggml_tensor* exp_A = ggml_exp(ctx, A_log);
struct ggml_tensor* A = ggml_neg(ctx, exp_A);
```

## X/Z切分 (GGML实现)

在XZ投影之后，需要将xz张量沿通道维度切分为x和z两部分：
```python
x, z = xz.chunk(2, dim=1)
```

### 维度说明
- xz: (batch, d_inner*2, seq_len) = (1, 64, 8)
- x: (batch, d_inner, seq_len) = (1, 32, 8)
- z: (batch, d_inner, seq_len) = (1, 32, 8)

### GGML实现
使用 `ggml_view_2d()` 从xz张量中提取x和z两个部分：
```c
// xz shape in GGML: (d_inner*2, seq_len*batch) = (64, 8)
int64_t d_inner = xz->ne[0] / 2;  // 32
int64_t seq_batch = xz->ne[1];    // 8

// x = xz[0:d_inner, :]
x = ggml_view_2d(ctx, xz, d_inner, seq_batch, xz->nb[1], 0);

// z = xz[d_inner:, :]
z = ggml_view_2d(ctx, xz, d_inner, seq_batch, xz->nb[1], d_inner * sizeof(float));
```

### 用途
- x: 用于后续的conv1d卷积和selective scan计算
- z: 用于门控机制，最终与selective scan输出相乘

## 因果卷积 Conv1d (GGML实现)

在x切分之后，需要对x进行因果卷积(causal convolution)并应用SiLU激活：
```python
x_conv = self.act(self.conv1d(x)[..., :seqlen])
```

### 实现方式 (严格参考 causal_conv.c)

使用 `ggml_conv_1d_dw` (深度可分离1D卷积) 实现因果卷积：

```c
// 1. 准备权重张量 - F16类型，shape (d_conv, 1, d_inner)
struct ggml_tensor* conv1d_weight_f16 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D_CONV, 1, D_INNER);

// 2. 准备输入张量 - F32类型，shape (seqlen, d_inner, batch)
struct ggml_tensor* x_3d = ggml_reshape_3d(ctx, x_permuted, seqlen, d_inner, batch);

// 3. 执行深度可分离卷积 (stride=1, padding=d_conv-1, dilation=1)
struct ggml_tensor* conv_out = ggml_conv_1d_dw(ctx, conv1d_weight_f16, x_3d, 1, d_conv-1, 1);

// 4. 截断到seqlen (因果卷积)
struct ggml_tensor* conv_truncated = ggml_view_3d(ctx, conv_out, seqlen, d_inner, batch, ...);

// 5. 添加偏置
struct ggml_tensor* bias_3d = ggml_reshape_3d(ctx, bias, 1, d_inner, 1);
struct ggml_tensor* conv_biased = ggml_add(ctx, conv_truncated, bias_3d);

// 6. SiLU激活
struct ggml_tensor* x_conv = ggml_silu(ctx, conv_biased);
```

### 关键要点

1. **权重类型**: kernel必须是F16类型，ggml_conv_1d_dw要求
2. **权重布局**: PyTorch (d_inner, 1, d_conv) -> GGML (d_conv, 1, d_inner)
3. **因果卷积**: 使用padding=d_conv-1，然后截断前seqlen个元素
4. **输入布局**: 从(d_inner, seqlen) permute为 (seqlen, d_inner, batch)

### 数据布局转换 (test.c中实现)

```c
// PyTorch权重转换为GGML F16格式
for (int c = 0; c < D_INNER; c++) {
    for (int k = 0; k < D_CONV; k++) {
        weight_f32_tmp[k + c * D_CONV] = conv1d_weight_data[c * D_CONV + k];
    }
}
ggml_fp32_to_fp16_row(weight_f32_tmp, conv_f16_data, weight_size);
```

## 输出投影 out_proj (GGML实现)

Selective Scan之后需要通过输出投影将d_inner维度映射回d_model：
```python
y = rearrange(y, "b d l -> b l d")
out = self.out_proj(y)
```

### 维度说明
- y: (batch, d_inner, seqlen) = (1, 32, 8)
- y_rearranged: (batch, seqlen, d_inner) = (1, 8, 32)
- out_proj_weight: (d_model, d_inner) = (16, 32)
- out: (batch, seqlen, d_model) = (1, 8, 16)

### GGML实现
```c
// y: {seqlen, d_inner, batch} -> permute -> {d_inner, seqlen, batch}
struct ggml_tensor* y_permuted = ggml_permute(ctx, output.y, 1, 0, 2, 3);
// reshape为2D: {d_inner, seqlen*batch}
struct ggml_tensor* y_2d = ggml_reshape_2d(ctx, ggml_cont(ctx, y_permuted), d_inner, seqlen * batch);
// 矩阵乘法: out = out_proj_weight @ y_2d -> {d_model, seqlen*batch}
struct ggml_tensor* out_2d = ggml_mul_mat(ctx, out_proj_weight, y_2d);
// reshape并转置回原布局: {d_model, seqlen, batch} -> {seqlen, d_model, batch}
struct ggml_tensor* out_3d = ggml_reshape_3d(ctx, out_2d, d_model, seqlen, batch);
output.out = ggml_permute(ctx, out_3d, 1, 0, 2, 3);
```

## Selective Scan (ggml_map_custom1 实现)

Selective Scan是Mamba的核心操作，实现了选择性状态空间模型的递归计算。本项目使用 `ggml_map_custom1` 自定义算子实现，参考 `/data1/lyk/Model/Vim-main/Src/selective_scan.c`。

### 核心算法

```c
// Mamba-1 Selective Scan
// for l in range(seq_len):
//     for d in range(d_inner):
//         dt = delta[d,l,b] + delta_bias[d]
//         if delta_softplus: dt = softplus(dt)
//         for n in range(d_state):
//             dA = exp(dt * A[n,d])  // A是负值
//             dB_u = dt * B[n,l,b] * u[d,l,b]
//             state[n,d,b] = state[n,d,b] * dA + dB_u
//             y += state[n,d,b] * C[n,l,b]
//         if D: y += D[d] * u[d,l,b]
//         if z: y *= silu(z[d,l,b])
//         out[d,l,b] = y
```

### 实现文件

- `Src/selective_scan.h` - 头文件
- `Src/selective_scan.c` - 使用 `ggml_map_custom1` 的实现

### API

```c
// 重置参数池 (每次构建计算图前调用)
void ggml_selective_scan_reset_pool(void);

// 创建selective scan算子
struct ggml_tensor * ggml_selective_scan(
    struct ggml_context * ctx,
    struct ggml_tensor * u,           // {d_inner, seqlen, batch}
    struct ggml_tensor * delta,       // {d_inner, seqlen, batch}
    struct ggml_tensor * A,           // {d_state, d_inner} 负值
    struct ggml_tensor * B,           // {d_state, seqlen, batch}
    struct ggml_tensor * C,           // {d_state, seqlen, batch}
    struct ggml_tensor * D,           // {d_inner} 可选
    struct ggml_tensor * z,           // {d_inner, seqlen, batch} 可选
    struct ggml_tensor * delta_bias,  // {d_inner} 可选
    bool delta_softplus               // 是否应用softplus
);
```

### 关键特点

1. **ggml_map_custom1**: 使用GGML自定义算子框架
2. **全局参数池**: 通过静态参数池传递多个张量参数
3. **数值稳定softplus**: 处理极端值避免溢出/下溢
4. **完整功能**: 包含D跳跃连接和z门控
5. **返回ggml_tensor***: 可直接集成到GGML计算图

### 与旧实现对比

| 特性 | 旧实现 (Custom_Selective_Scan_GGML) | 新实现 (ggml_selective_scan) |
|------|-------------------------------------|------------------------------|
| 实现方式 | 手动布局转换 + CPU计算 | ggml_map_custom1 |
| 返回类型 | struct Selective_Scan_Output | ggml_tensor* |
| 参数传递 | 函数参数 | 全局参数池 |
| 代码简洁性 | 复杂 | 简洁 |

## GGML库依赖

GGML库位置: `/data1/lyk/Model/Vim-main/ggml`
- 头文件: `ggml/include/ggml.h`, `ggml-cpu.h`
- 库文件: `ggml/build/src/libggml.so`, `libggml-base.so`, `libggml-cpu.so`
