#Presented by KeJi
#Date : 2026-01-04

"""
生成XZ输入投影的参考输出，用于验证C代码
xz = input @ in_proj_weight.T
"""

import os
import numpy as np

def Main():
    data_dir = os.path.join(os.path.dirname(__file__), 'mamba_data')
    
    # 加载输入 (1, 8, 16)
    input_data = np.fromfile(os.path.join(data_dir, 'input.bin'), dtype=np.float32)
    input_data = input_data.reshape(1, 8, 16)
    
    # 加载权重 (64, 16)
    weight_data = np.fromfile(os.path.join(data_dir, 'in_proj_weight.bin'), dtype=np.float32)
    weight_data = weight_data.reshape(64, 16)
    
    # 计算xz投影: output = input @ weight.T
    # (1, 8, 16) @ (16, 64) = (1, 8, 64)
    xz_output = np.matmul(input_data, weight_data.T)
    
    # 保存参考输出
    output_file = os.path.join(data_dir, 'xz_proj_ref.bin')
    xz_output.astype(np.float32).tofile(output_file)
    
    # 保存形状
    shape_file = os.path.join(data_dir, 'xz_proj_ref_shape.txt')
    with open(shape_file, 'w') as f:
        f.write(','.join(map(str, xz_output.shape)))
    
    # 保存文本格式
    np.savetxt(os.path.join(data_dir, 'xz_proj_ref.txt'), xz_output.flatten(), fmt='%.6f')
    
    print(f"Input shape: {input_data.shape}")
    print(f"Weight shape: {weight_data.shape}")
    print(f"XZ output shape: {xz_output.shape}")
    print(f"\nXZ output (first 2 positions):")
    for i in range(2):
        print(f"  [{i}]: {xz_output[0, i, :]}")
    print(f"\nSaved to: {output_file}")

if __name__ == "__main__":
    Main()
