#Presented by KeJi
#Date : 2026-01-05

import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), 'mamba_data')

# Vim Tiny 配置参数
BATCH_SIZE = 1
SEQ_LEN = 197       # vim tiny: 196 patches + 1 cls token
D_MODEL = 192       # vim tiny embed_dim
D_INNER = 384       # d_model * expand (192 * 2)
D_INNER_X2 = 768    # d_inner * 2
D_STATE = 16
DT_RANK = 12        # ceil(d_model/16) = ceil(192/16) = 12
X_SIZE = BATCH_SIZE * SEQ_LEN * D_INNER

# 输出文件
PYTHON_OUTPUT_FILE = 'output.bin'           # Python Mamba输出
VISION_MAMBA_OUT_FILE = 'vision_mamba_out.bin'  # vision_mamba_output.c输出


def Load_Bin(filename, shape):
    """加载二进制文件"""
    data = np.fromfile(filename, dtype=np.float32)
    return data.reshape(shape)


def Verify_Tensor(name, ref_file, ggml_file, shape, tolerance=1e-5):
    """验证单个张量"""
    print(f"\n--- {name} 验证 ---")
    
    ref = Load_Bin(os.path.join(DATA_DIR, ref_file), shape)
    
    ggml_path = os.path.join(DATA_DIR, ggml_file)
    if not os.path.exists(ggml_path):
        print(f"Error: {ggml_path} 不存在，请先运行测试程序")
        return False
    
    ggml = Load_Bin(ggml_path, shape)
    
    print(f"Shape: {shape}")
    print(f"Ref[0]: {ref.flatten()[:8]}...")
    print(f"GGML[0]: {ggml.flatten()[:8]}...")
    
    diff = np.abs(ref - ggml)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    print(f"Max diff: {max_diff:.6e}")
    print(f"Mean diff: {mean_diff:.6e}")
    
    match = max_diff < tolerance
    print(f"验证: {'PASS' if match else 'FAIL'}")
    
    return match


def Compute_Correlation_Analysis(ref, ggml, name="输出"):
    """计算两个张量之间的相关性分析"""
    ref_flat = ref.flatten()
    ggml_flat = ggml.flatten()
    
    # 皮尔逊相关系数
    pearson_corr = np.corrcoef(ref_flat, ggml_flat)[0, 1]
    
    # 余弦相似度
    cosine_sim = np.dot(ref_flat, ggml_flat) / (np.linalg.norm(ref_flat) * np.linalg.norm(ggml_flat))
    
    # R² (决定系数)
    ss_res = np.sum((ref_flat - ggml_flat) ** 2)
    ss_tot = np.sum((ref_flat - np.mean(ref_flat)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    # 均方根误差 (RMSE)
    rmse = np.sqrt(np.mean((ref_flat - ggml_flat) ** 2))
    
    # 平均绝对误差 (MAE)
    mae = np.mean(np.abs(ref_flat - ggml_flat))
    
    # 最大值范围 (用于归一化误差)
    value_range = np.max(ref_flat) - np.min(ref_flat)
    nrmse = rmse / value_range if value_range > 0 else 0
    
    print(f"\n=== {name}相关性分析 ===")
    print(f"  皮尔逊相关系数 (Pearson r):  {pearson_corr:.6f}")
    print(f"  余弦相似度 (Cosine Sim):     {cosine_sim:.6f}")
    print(f"  决定系数 (R²):               {r_squared:.6f}")
    print(f"  均方根误差 (RMSE):           {rmse:.6e}")
    print(f"  归一化RMSE (NRMSE):          {nrmse:.4f} ({nrmse*100:.2f}%)")
    print(f"  平均绝对误差 (MAE):          {mae:.6e}")
    print(f"  值范围: [{np.min(ref_flat):.4f}, {np.max(ref_flat):.4f}]")
    
    return {
        'pearson': pearson_corr,
        'cosine': cosine_sim,
        'r_squared': r_squared,
        'rmse': rmse,
        'nrmse': nrmse,
        'mae': mae
    }


def Verify_Vision_Mamba_Output():
    """验证vision_mamba_output.c的输出与Python原始输出"""
    print("\n" + "=" * 60)
    print("Vision Mamba Output 验证 (vision_mamba_output.c)")
    print("=" * 60)
    
    out_shape = (BATCH_SIZE * SEQ_LEN, D_MODEL)
    
    # 加载Python输出 (参考结果)
    python_out_path = os.path.join(DATA_DIR, PYTHON_OUTPUT_FILE)
    if not os.path.exists(python_out_path):
        print(f"\nError: {python_out_path} 不存在")
        print("请先运行: python vision_mamba_python.py")
        return None
    
    python_out = Load_Bin(python_out_path, out_shape)
    print(f"\nPython输出文件: {PYTHON_OUTPUT_FILE}")
    print(f"  Shape: {out_shape}")
    print(f"  前8个值: {python_out.flatten()[:8]}")
    
    # 加载vision_mamba_output.c输出
    vm_out_path = os.path.join(DATA_DIR, VISION_MAMBA_OUT_FILE)
    if not os.path.exists(vm_out_path):
        print(f"\nError: {vm_out_path} 不存在")
        print("请先运行: ./vision_mamba_output")
        return None
    
    vm_out = Load_Bin(vm_out_path, out_shape)
    print(f"\nVision Mamba C输出文件: {VISION_MAMBA_OUT_FILE}")
    print(f"  Shape: {out_shape}")
    print(f"  前8个值: {vm_out.flatten()[:8]}")
    
    # 基本差异统计
    diff = np.abs(python_out - vm_out)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    print(f"\n--- 差异统计 ---")
    print(f"  Max diff:  {max_diff:.6e}")
    print(f"  Mean diff: {mean_diff:.6e}")
    
    # 相关性分析
    analysis = Compute_Correlation_Analysis(python_out, vm_out, "Vision Mamba输出")
    
    # 打印关键位置的比较
    print(f"\n--- 逐位置比较 (前5个序列位置) ---")
    for pos in range(min(5, SEQ_LEN)):
        py_vals = python_out[pos, :4]
        vm_vals = vm_out[pos, :4]
        pos_diff = np.max(np.abs(py_vals - vm_vals))
        print(f"  位置{pos:3d}: Python={py_vals} vs C={vm_vals}, MaxDiff={pos_diff:.4e}")
    
    # 判定结果
    # 由于F16精度损失和累积误差，使用相关性而非绝对误差
    is_pass = analysis['pearson'] > 0.99 and analysis['cosine'] > 0.99
    
    print(f"\n--- 验证结果 ---")
    if is_pass:
        print(f"  ✓ PASS: 皮尔逊相关系数={analysis['pearson']:.6f} > 0.99")
        print(f"  ✓ PASS: 余弦相似度={analysis['cosine']:.6f} > 0.99")
    else:
        if analysis['pearson'] <= 0.99:
            print(f"  ✗ FAIL: 皮尔逊相关系数={analysis['pearson']:.6f} <= 0.99")
        if analysis['cosine'] <= 0.99:
            print(f"  ✗ FAIL: 余弦相似度={analysis['cosine']:.6f} <= 0.99")
    
    return is_pass, analysis


def Verify_Test_Intermediate(results):
    """验证test.c生成的中间结果（可选，仅当文件存在时验证）"""
    print("\n" + "=" * 50)
    print("中间结果验证 (test.c输出)")
    print("=" * 50)
    
    # 检查是否有test.c生成的中间结果
    ggml_files = ['A_ggml.bin', 'x_ggml.bin', 'z_ggml.bin', 'x_conv_ggml.bin',
                  'dt_ggml.bin', 'B_ggml.bin', 'C_ggml.bin', 'y_ggml.bin', 'out_ggml.bin']
    has_ggml_files = any(os.path.exists(os.path.join(DATA_DIR, f)) for f in ggml_files)
    
    if not has_ggml_files:
        print("\n跳过中间结果验证: 未找到test.c生成的_ggml.bin文件")
        print("如需验证中间结果，请运行: ./test_vision_mamba")
        return
    
    # 验证A矩阵
    A_shape = (D_INNER, D_STATE)
    if os.path.exists(os.path.join(DATA_DIR, 'A_ggml.bin')):
        results.append(('A Matrix', Verify_Tensor('A矩阵', 'A.bin', 'A_ggml.bin', A_shape)))
    
    # 验证A_b矩阵
    if os.path.exists(os.path.join(DATA_DIR, 'A_b_ggml.bin')):
        results.append(('A_b Matrix', Verify_Tensor('A_b矩阵', 'A_b.bin', 'A_b_ggml.bin', A_shape)))
    
    # 验证X切分
    x_shape = (BATCH_SIZE * SEQ_LEN, D_INNER)
    if os.path.exists(os.path.join(DATA_DIR, 'x_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'x_ref.bin')):
        results.append(('X Split', Verify_Tensor('X切分', 'x_ref.bin', 'x_ggml.bin', x_shape)))
    
    # 验证Z切分
    if os.path.exists(os.path.join(DATA_DIR, 'z_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'z_ref.bin')):
        results.append(('Z Split', Verify_Tensor('Z切分', 'z_ref.bin', 'z_ggml.bin', x_shape)))
    
    # 验证X_conv
    if os.path.exists(os.path.join(DATA_DIR, 'x_conv_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'x_conv_ref.bin')):
        results.append(('X Conv', Verify_Tensor('X_conv', 'x_conv_ref.bin', 'x_conv_ggml.bin', x_shape, tolerance=1e-3)))
    
    # 验证dt
    dt_shape = (BATCH_SIZE * SEQ_LEN, D_INNER)
    if os.path.exists(os.path.join(DATA_DIR, 'dt_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'dt_ref.bin')):
        results.append(('dt', Verify_Tensor('dt', 'dt_ref.bin', 'dt_ggml.bin', dt_shape, tolerance=1e-3)))
    
    # 验证B矩阵
    B_shape = (BATCH_SIZE * SEQ_LEN, D_STATE)
    if os.path.exists(os.path.join(DATA_DIR, 'B_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'B_ref.bin')):
        results.append(('B', Verify_Tensor('B', 'B_ref.bin', 'B_ggml.bin', B_shape, tolerance=1e-3)))
    
    # 验证C矩阵
    C_shape = (BATCH_SIZE * SEQ_LEN, D_STATE)
    if os.path.exists(os.path.join(DATA_DIR, 'C_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'C_ref.bin')):
        results.append(('C', Verify_Tensor('C', 'C_ref.bin', 'C_ggml.bin', C_shape, tolerance=1e-3)))
    
    # 验证y
    y_shape = (BATCH_SIZE * SEQ_LEN, D_INNER)
    if os.path.exists(os.path.join(DATA_DIR, 'y_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'y_ref.bin')):
        results.append(('y (selective_scan)', Verify_Tensor('y (selective_scan)', 'y_ref.bin', 'y_ggml.bin', y_shape, tolerance=1e-2)))
    
    # 验证out
    out_shape = (BATCH_SIZE * SEQ_LEN, D_MODEL)
    if os.path.exists(os.path.join(DATA_DIR, 'out_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'out_ref.bin')):
        results.append(('out (out_proj)', Verify_Tensor('out (out_proj)', 'out_ref.bin', 'out_ggml.bin', out_shape, tolerance=1e-2)))


def Verify_Test_Bidirectional(results):
    """验证test.c生成的双向结果（可选）"""
    print("\n" + "=" * 50)
    print("双向selective scan验证 (test.c输出)")
    print("=" * 50)
    
    x_shape = (BATCH_SIZE * SEQ_LEN, D_INNER)
    y_shape = (BATCH_SIZE * SEQ_LEN, D_INNER)
    xz_shape = (BATCH_SIZE * SEQ_LEN, D_INNER_X2)
    
    # 检查是否有双向结果文件
    bi_files = ['xz_flipped_ggml.bin', 'x_b_ggml.bin', 'y_b_ggml.bin']
    has_bi_files = any(os.path.exists(os.path.join(DATA_DIR, f)) for f in bi_files)
    
    if not has_bi_files:
        print("\n跳过双向验证: 未找到双向_ggml.bin文件")
        return
    
    # 验证xz_flipped
    if os.path.exists(os.path.join(DATA_DIR, 'xz_flipped_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'xz_flipped_ref.bin')):
        results.append(('xz_flipped', Verify_Tensor('xz_flipped', 'xz_flipped_ref.bin', 'xz_flipped_ggml.bin', xz_shape, tolerance=1e-5)))
    
    # 验证x_b
    if os.path.exists(os.path.join(DATA_DIR, 'x_b_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'x_b_ref.bin')):
        results.append(('x_b', Verify_Tensor('x_b (反向)', 'x_b_ref.bin', 'x_b_ggml.bin', x_shape, tolerance=1e-5)))
    
    # 验证x_conv_b
    if os.path.exists(os.path.join(DATA_DIR, 'x_conv_b_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'x_conv_b_ref.bin')):
        results.append(('x_conv_b', Verify_Tensor('x_conv_b (反向卷积)', 'x_conv_b_ref.bin', 'x_conv_b_ggml.bin', x_shape, tolerance=1e-3)))
    
    # 验证y_b
    if os.path.exists(os.path.join(DATA_DIR, 'y_b_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'y_b_ref.bin')):
        results.append(('y_b', Verify_Tensor('y_b (反向selective_scan)', 'y_b_ref.bin', 'y_b_ggml.bin', y_shape, tolerance=1e-2)))
    
    # 验证y_b_flipped
    if os.path.exists(os.path.join(DATA_DIR, 'y_b_flipped_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'y_b_flipped_ref.bin')):
        results.append(('y_b_flipped', Verify_Tensor('y_b_flipped (翻转回来)', 'y_b_flipped_ref.bin', 'y_b_flipped_ggml.bin', y_shape, tolerance=1e-2)))
    
    # 验证y_combined
    if os.path.exists(os.path.join(DATA_DIR, 'y_combined_ggml.bin')) and os.path.exists(os.path.join(DATA_DIR, 'y_combined_ref.bin')):
        results.append(('y_combined', Verify_Tensor('y_combined (正向+反向)', 'y_combined_ref.bin', 'y_combined_ggml.bin', y_shape, tolerance=1e-2)))


def Main():
    """验证Vision Mamba输出"""
    
    print("=" * 60)
    print("Vision Mamba C实现验证")
    print("=" * 60)
    
    results = []
    
    # ========== Vision Mamba Output验证（主要验证） ==========
    vm_result = Verify_Vision_Mamba_Output()
    if vm_result is not None:
        is_pass, analysis = vm_result
        results.append(('Vision Mamba Output (C vs Python)', is_pass))
    
    # ========== 中间结果验证（可选，仅当test.c生成的文件存在时） ==========
    Verify_Test_Intermediate(results)
    Verify_Test_Bidirectional(results)
    
    # 总结
    print("\n" + "=" * 60)
    print("验证总结")
    print("=" * 60)
    
    all_pass = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_pass = False
    
    print()
    if all_pass:
        print("=" * 60)
        print("所有验证通过!")
        print("=" * 60)
    else:
        print("=" * 60)
        print("存在验证失败项!")
        print("=" * 60)
    
    # 打印相关性总结
    if vm_result is not None:
        _, analysis = vm_result
        print("\n" + "=" * 60)
        print("Vision Mamba C实现 相关性总结")
        print("=" * 60)
        print(f"  皮尔逊相关系数: {analysis['pearson']:.6f}")
        print(f"  余弦相似度:     {analysis['cosine']:.6f}")
        print(f"  决定系数 R²:    {analysis['r_squared']:.6f}")
        print(f"  归一化RMSE:     {analysis['nrmse']*100:.2f}%")
        
        if analysis['pearson'] > 0.999:
            print("\n  结论: 非常高的相关性，实现几乎完全一致")
        elif analysis['pearson'] > 0.99:
            print("\n  结论: 高相关性，实现正确，存在少量数值误差")
        elif analysis['pearson'] > 0.95:
            print("\n  结论: 良好相关性，实现基本正确，存在一定数值误差")
        else:
            print("\n  结论: 相关性较低，需要检查实现")
    
    return all_pass


if __name__ == "__main__":
    Main()
