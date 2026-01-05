#Presented by KeJi
#Date : 2026-01-05

"""
验证vision_mamba_output.c的输出与Python参考输出的相关性
"""

import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), 'mamba_data')

# Vim Tiny 配置参数
BATCH_SIZE = 1
SEQ_LEN = 197       # vim tiny: 196 patches + 1 cls token
D_MODEL = 192       # vim tiny embed_dim

# 输出文件
PYTHON_OUTPUT_FILE = 'output.bin'               # Python Mamba输出
VISION_MAMBA_OUT_FILE = 'vision_mamba_out.bin'  # vision_mamba_output.c输出


def Load_Bin(filename, shape):
    """加载二进制文件"""
    data = np.fromfile(filename, dtype=np.float32)
    return data.reshape(shape)


def Compute_Correlation_Analysis(ref, ggml):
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
    
    # 最大差异
    max_diff = np.max(np.abs(ref_flat - ggml_flat))
    mean_diff = np.mean(np.abs(ref_flat - ggml_flat))
    
    return {
        'pearson': pearson_corr,
        'cosine': cosine_sim,
        'r_squared': r_squared,
        'rmse': rmse,
        'nrmse': nrmse,
        'mae': mae,
        'max_diff': max_diff,
        'mean_diff': mean_diff,
        'value_range': value_range
    }


def Main():
    """验证vision_mamba_output.c的输出与Python原始输出"""
    print("=" * 60)
    print("Vision Mamba Output 相关性验证")
    print("=" * 60)
    
    out_shape = (BATCH_SIZE * SEQ_LEN, D_MODEL)
    
    # 加载Python输出 (参考结果)
    python_out_path = os.path.join(DATA_DIR, PYTHON_OUTPUT_FILE)
    if not os.path.exists(python_out_path):
        print(f"\nError: {python_out_path} 不存在")
        print("请先运行: python vision_mamba_python.py")
        return False
    
    python_out = Load_Bin(python_out_path, out_shape)
    
    # 加载vision_mamba_output.c输出
    vm_out_path = os.path.join(DATA_DIR, VISION_MAMBA_OUT_FILE)
    if not os.path.exists(vm_out_path):
        print(f"\nError: {vm_out_path} 不存在")
        print("请先运行: ./vision_mamba_output")
        return False
    
    vm_out = Load_Bin(vm_out_path, out_shape)
    
    # 基本信息
    print(f"\n--- 输出信息 ---")
    print(f"Shape: {out_shape} (seq_len={SEQ_LEN}, d_model={D_MODEL})")
    print(f"Total elements: {python_out.size}")
    
    print(f"\nPython输出: {PYTHON_OUTPUT_FILE}")
    print(f"  前8个值: {python_out.flatten()[:8]}")
    print(f"  值范围: [{np.min(python_out):.4f}, {np.max(python_out):.4f}]")
    
    print(f"\nC实现输出: {VISION_MAMBA_OUT_FILE}")
    print(f"  前8个值: {vm_out.flatten()[:8]}")
    print(f"  值范围: [{np.min(vm_out):.4f}, {np.max(vm_out):.4f}]")
    
    # 相关性分析
    analysis = Compute_Correlation_Analysis(python_out, vm_out)
    
    print(f"\n" + "=" * 60)
    print("相关性分析")
    print("=" * 60)
    print(f"  皮尔逊相关系数 (Pearson r):  {analysis['pearson']:.6f}")
    print(f"  余弦相似度 (Cosine Sim):     {analysis['cosine']:.6f}")
    print(f"  决定系数 (R²):               {analysis['r_squared']:.6f}")
    print(f"  均方根误差 (RMSE):           {analysis['rmse']:.6e}")
    print(f"  归一化RMSE (NRMSE):          {analysis['nrmse']:.4f} ({analysis['nrmse']*100:.2f}%)")
    print(f"  平均绝对误差 (MAE):          {analysis['mae']:.6e}")
    print(f"  最大差异 (Max Diff):         {analysis['max_diff']:.6e}")
    print(f"  平均差异 (Mean Diff):        {analysis['mean_diff']:.6e}")
    
    # 逐位置比较
    print(f"\n" + "=" * 60)
    print("逐位置比较 (前5个序列位置)")
    print("=" * 60)
    for pos in range(min(5, SEQ_LEN)):
        py_vals = python_out[pos, :4]
        vm_vals = vm_out[pos, :4]
        pos_diff = np.max(np.abs(py_vals - vm_vals))
        print(f"  位置{pos:3d}: Python={py_vals}")
        print(f"          C    ={vm_vals}, MaxDiff={pos_diff:.4e}")
    
    # 判定结果
    is_pass = analysis['pearson'] > 0.99 and analysis['cosine'] > 0.99
    
    print(f"\n" + "=" * 60)
    print("验证结果")
    print("=" * 60)
    if is_pass:
        print(f"  ✓ PASS: 皮尔逊相关系数 = {analysis['pearson']:.6f} > 0.99")
        print(f"  ✓ PASS: 余弦相似度 = {analysis['cosine']:.6f} > 0.99")
    else:
        if analysis['pearson'] <= 0.99:
            print(f"  ✗ FAIL: 皮尔逊相关系数 = {analysis['pearson']:.6f} <= 0.99")
        if analysis['cosine'] <= 0.99:
            print(f"  ✗ FAIL: 余弦相似度 = {analysis['cosine']:.6f} <= 0.99")
    
    # 结论
    print(f"\n" + "=" * 60)
    print("结论")
    print("=" * 60)
    if analysis['pearson'] > 0.999:
        print("  非常高的相关性，C实现与Python实现几乎完全一致")
    elif analysis['pearson'] > 0.99:
        print("  高相关性，C实现正确，存在少量数值误差（F16精度损失）")
    elif analysis['pearson'] > 0.95:
        print("  良好相关性，C实现基本正确，存在一定数值误差")
    else:
        print("  相关性较低，需要检查C实现")
    
    print(f"\n" + "=" * 60)
    
    return is_pass


if __name__ == "__main__":
    Main()
