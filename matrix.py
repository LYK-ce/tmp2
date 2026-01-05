#Presented by KeJi
#Date : 2026-01-04

import torch
import torch.nn as nn
import numpy as np

def Main():
    """主函数：初始化16x16线性层，运行并保存数据"""
    
    # 设置随机种子确保可重复性
    torch.manual_seed(45)
    np.random.seed(45)
    
    # 创建16x16线性层（无偏置，简化对比）
    linear_layer = nn.Linear(16, 16, bias=False)
    
    # 随机初始化输入 (batch_size=1, features=16)
    input_tensor = torch.randn(1, 16)
    
    # 前向传播
    output_tensor = linear_layer(input_tensor)
    
    # 获取权重矩阵 (out_features, in_features) = (16, 16)
    weight_matrix = linear_layer.weight.data
    
    # 保存为二进制文件（便于C读取）
    # 使用float32格式
    weight_matrix.numpy().astype(np.float32).tofile('weight.bin')
    input_tensor.numpy().astype(np.float32).tofile('input.bin')
    output_tensor.detach().numpy().astype(np.float32).tofile('output.bin')
    
    # 同时保存为文本格式（便于调试）
    np.savetxt('weight.txt', weight_matrix.numpy(), fmt='%.6f')
    np.savetxt('input.txt', input_tensor.numpy(), fmt='%.6f')
    np.savetxt('output.txt', output_tensor.detach().numpy(), fmt='%.6f')
    
    print("权重矩阵形状:", weight_matrix.shape)
    print("输入张量形状:", input_tensor.shape)
    print("输出张量形状:", output_tensor.shape)
    print("\n输入:")
    print(input_tensor.numpy())
    print("\n输出:")
    print(output_tensor.detach().numpy())
    print("\n数据已保存到 weight.bin, input.bin, output.bin")

if __name__ == "__main__":
    Main()
