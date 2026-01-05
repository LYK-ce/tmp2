#Presented by KeJi
#Date : 2026-01-04

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mamba-1p1p1'))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange
from mamba_ssm.modules.mamba_simple import Mamba


def Save_Tensor(tensor, name, output_dir):
    """保存张量为二进制和文本格式"""
    data = tensor.detach().cpu().numpy().astype(np.float32)
    data.tofile(os.path.join(output_dir, f'{name}.bin'))
    
    # 保存形状信息
    shape_file = os.path.join(output_dir, f'{name}_shape.txt')
    with open(shape_file, 'w') as f:
        f.write(','.join(map(str, data.shape)))
    
    # 展平后保存文本（便于调试）
    np.savetxt(os.path.join(output_dir, f'{name}.txt'), data.flatten(), fmt='%.6f')


def Selective_Scan_Ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                       return_last_state=False):
    """
    Python参考实现的Selective Scan
    与mamba_ssm.ops.selective_scan_interface中的selective_scan_ref相同
    """
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    is_variable_B = B.dim() >= 3
    is_variable_C = C.dim() >= 3
    
    B = B.float()
    C = C.float()
    
    x = A.new_zeros((batch, dim, dstate))
    ys = []
    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
    if not is_variable_B:
        deltaB_u = torch.einsum('bdl,dn,bdl->bdln', delta, B, u)
    else:
        if B.dim() == 3:
            deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)
        else:
            deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B, u)
    
    last_state = None
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        if not is_variable_C:
            y = torch.einsum('bdn,dn->bd', x, C)
        else:
            if C.dim() == 3:
                y = torch.einsum('bdn,bn->bd', x, C[:, :, i])
            else:
                y = torch.einsum('bdn,bdn->bd', x, C[:, :, :, i])
        if i == u.shape[2] - 1:
            last_state = x
        ys.append(y)
    y = torch.stack(ys, dim=2)  # (batch dim L)
    out = y if D is None else y + u * rearrange(D, "d -> d 1")
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return out if not return_last_state else (out, last_state)


def Main():
    """主函数：初始化Mamba块，运行并保存数据"""
    
    # 设置随机种子确保可重复性
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 创建输出目录
    output_dir = os.path.join(os.path.dirname(__file__), 'mamba_data')
    os.makedirs(output_dir, exist_ok=True)
    
    # Vim Tiny 配置 (完整配置)
    D_MODEL = 192       # embed_dim (vim tiny标准)
    D_STATE = 16        # SSM状态维度
    D_CONV = 4          # 卷积核大小
    EXPAND = 2          # 扩展因子
    BIMAMBA_TYPE = "v2" # 双向mamba类型
    IF_DIVIDE_OUT = True
    
    # 创建Mamba块（启用快速路径以支持双向selective scan）
    mamba_block = Mamba(
        d_model=D_MODEL,
        d_state=D_STATE,
        d_conv=D_CONV,
        expand=EXPAND,
        bimamba_type=BIMAMBA_TYPE,
        if_divide_out=IF_DIVIDE_OUT,
        use_fast_path=True,  # 启用双向selective scan
        layer_idx=0,
        device='cuda',
        dtype=torch.float32
    )
    
    mamba_block.eval()
    
    # 计算派生参数
    D_INNER = EXPAND * D_MODEL  # 384 (192 * 2)
    DT_RANK = (D_MODEL + 15) // 16  # ceil(192/16) = 12
    
    print(f"d_model: {D_MODEL}")
    print(f"d_state: {D_STATE}")
    print(f"d_conv: {D_CONV}")
    print(f"d_inner: {D_INNER}")
    print(f"dt_rank: {DT_RANK}")
    print(f"bimamba_type: {BIMAMBA_TYPE}")
    
    # 随机初始化输入 (batch=1, seq_len=197, d_model=192)
    # vim tiny: 224x224图像, 16x16 patch, 14x14=196 patches + 1 cls token = 197
    BATCH_SIZE = 1
    SEQ_LEN = 197
    input_tensor = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL, dtype=torch.float32).cuda()
    
    # 前向传播
    with torch.no_grad():
        output_tensor = mamba_block(input_tensor)
    
    # 计算中间结果: xz投影和x/z切分
    with torch.no_grad():
        # xz = in_proj(input) -> (batch, seq_len, d_inner*2)
        xz = rearrange(
            mamba_block.in_proj.weight @ rearrange(input_tensor, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=SEQ_LEN,
        )
        # x, z = xz.chunk(2, dim=1)
        x, z = xz.chunk(2, dim=1)
        
        # x_conv = silu(conv1d(x))[..., :seqlen]
        x_conv = mamba_block.act(mamba_block.conv1d(x)[..., :SEQ_LEN])
        
        # x_dbl = x_proj(rearrange(x_conv, "b d l -> (b l) d"))
        x_conv_rearranged = rearrange(x_conv, "b d l -> (b l) d")
        x_dbl = mamba_block.x_proj(x_conv_rearranged)
        
        # dt, B, C = split(x_dbl, [dt_rank, d_state, d_state], dim=-1)
        dt_raw, B_raw, C_raw = torch.split(x_dbl, [DT_RANK, D_STATE, D_STATE], dim=-1)
        
        # dt = dt_proj.weight @ dt.t()
        dt_projected = mamba_block.dt_proj.weight @ dt_raw.t()
        
        # dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
        dt = rearrange(dt_projected, "d (b l) -> b d l", l=SEQ_LEN)
        
        # B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen)
        B = rearrange(B_raw, "(b l) dstate -> b dstate l", l=SEQ_LEN).contiguous()
        
        # C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen)
        C = rearrange(C_raw, "(b l) dstate -> b dstate l", l=SEQ_LEN).contiguous()
        
        # 计算A
        A = -torch.exp(mamba_block.A_log.float())
        
        # Selective Scan (正向)
        # 调用参考实现
        y = Selective_Scan_Ref(
            x_conv,  # u: (batch, d_inner, seqlen)
            dt,      # delta: (batch, d_inner, seqlen)
            A,       # A: (d_inner, d_state)
            B,       # B: (batch, d_state, seqlen)
            C,       # C: (batch, d_state, seqlen)
            D=mamba_block.D.float(),  # D: (d_inner,)
            z=z,     # z: (batch, d_inner, seqlen)
            delta_bias=mamba_block.dt_proj.bias.float(),  # delta_bias: (d_inner,)
            delta_softplus=True,
            return_last_state=False
        )
        
        # ========== 双向selective scan (bimamba_type="v2") ==========
        # 第一步: xz.flip([-1]) - 对序列维度翻转
        xz_flipped = xz.flip([-1])  # (batch, d_inner*2, seqlen) -> 翻转最后一维
        
        # 第二步: 从翻转的xz分离x_b和z_b
        x_b, z_b = xz_flipped.chunk(2, dim=1)
        
        # 第三步: 反向卷积 - 使用conv1d_b
        x_conv_b = mamba_block.act(mamba_block.conv1d_b(x_b)[..., :SEQ_LEN])
        
        # 第四步: x_proj_b投影
        x_conv_b_rearranged = rearrange(x_conv_b, "b d l -> (b l) d")
        x_dbl_b = mamba_block.x_proj_b(x_conv_b_rearranged)
        
        # 第五步: dt_b, B_b, C_b切分
        dt_raw_b, B_raw_b, C_raw_b = torch.split(x_dbl_b, [DT_RANK, D_STATE, D_STATE], dim=-1)
        
        # dt_b投影
        dt_projected_b = mamba_block.dt_proj_b.weight @ dt_raw_b.t()
        dt_b = rearrange(dt_projected_b, "d (b l) -> b d l", l=SEQ_LEN)
        
        # B_b和C_b重排
        B_b = rearrange(B_raw_b, "(b l) dstate -> b dstate l", l=SEQ_LEN).contiguous()
        C_b = rearrange(C_raw_b, "(b l) dstate -> b dstate l", l=SEQ_LEN).contiguous()
        
        # 计算A_b
        A_b = -torch.exp(mamba_block.A_b_log.float())
        
        # 第六步: 反向Selective Scan
        y_b = Selective_Scan_Ref(
            x_conv_b,  # u: (batch, d_inner, seqlen)
            dt_b,      # delta: (batch, d_inner, seqlen)
            A_b,       # A_b: (d_inner, d_state)
            B_b,       # B: (batch, d_state, seqlen)
            C_b,       # C: (batch, d_state, seqlen)
            D=mamba_block.D_b.float(),  # D_b: (d_inner,)
            z=z_b,     # z: (batch, d_inner, seqlen)
            delta_bias=mamba_block.dt_proj_b.bias.float(),  # delta_bias: (d_inner,)
            delta_softplus=True,
            return_last_state=False
        )
        
        # 第七步: y_b.flip([-1])翻转回来
        y_b_flipped = y_b.flip([-1])
        
        # 第八步: 合并正向和反向结果
        if IF_DIVIDE_OUT:
            y_combined = (y + y_b_flipped) / 2
        else:
            y_combined = y + y_b_flipped
        
        # out_proj: y_combined -> out
        y_combined_rearranged = rearrange(y_combined, "b d l -> b l d")
        out = mamba_block.out_proj(y_combined_rearranged)
    
    # 保存配置信息
    config_file = os.path.join(output_dir, 'config.txt')
    with open(config_file, 'w') as f:
        f.write(f"d_model={D_MODEL}\n")
        f.write(f"d_state={D_STATE}\n")
        f.write(f"d_conv={D_CONV}\n")
        f.write(f"expand={EXPAND}\n")
        f.write(f"d_inner={D_INNER}\n")
        f.write(f"dt_rank={DT_RANK}\n")
        f.write(f"bimamba_type={BIMAMBA_TYPE}\n")
        f.write(f"if_divide_out={IF_DIVIDE_OUT}\n")
        f.write(f"batch_size={BATCH_SIZE}\n")
        f.write(f"seq_len={SEQ_LEN}\n")
    
    # 保存输入
    Save_Tensor(input_tensor, 'input', output_dir)
    
    # 保存输出
    Save_Tensor(output_tensor, 'output', output_dir)
    
    # 保存模型参数
    Save_Tensor(mamba_block.in_proj.weight, 'in_proj_weight', output_dir)
    Save_Tensor(mamba_block.conv1d.weight, 'conv1d_weight', output_dir)
    Save_Tensor(mamba_block.conv1d.bias, 'conv1d_bias', output_dir)
    Save_Tensor(mamba_block.x_proj.weight, 'x_proj_weight', output_dir)
    Save_Tensor(mamba_block.dt_proj.weight, 'dt_proj_weight', output_dir)
    Save_Tensor(mamba_block.dt_proj.bias, 'dt_proj_bias', output_dir)
    Save_Tensor(mamba_block.A_log, 'A_log', output_dir)
    
    # A = -exp(A_log)
    A_tensor = -torch.exp(mamba_block.A_log.float())
    Save_Tensor(A_tensor, 'A', output_dir)
    
    Save_Tensor(mamba_block.D, 'D', output_dir)
    Save_Tensor(mamba_block.out_proj.weight, 'out_proj_weight', output_dir)
    
    # bimamba_type="v2" 额外参数
    if BIMAMBA_TYPE == "v2":
        Save_Tensor(mamba_block.A_b_log, 'A_b_log', output_dir)
        A_b = -torch.exp(mamba_block.A_b_log.float())
        Save_Tensor(A_b, 'A_b', output_dir)
        Save_Tensor(mamba_block.conv1d_b.weight, 'conv1d_b_weight', output_dir)
        Save_Tensor(mamba_block.conv1d_b.bias, 'conv1d_b_bias', output_dir)
        Save_Tensor(mamba_block.x_proj_b.weight, 'x_proj_b_weight', output_dir)
        Save_Tensor(mamba_block.dt_proj_b.weight, 'dt_proj_b_weight', output_dir)
        Save_Tensor(mamba_block.dt_proj_b.bias, 'dt_proj_b_bias', output_dir)
        Save_Tensor(mamba_block.D_b, 'D_b', output_dir)
    
    xz_for_c = rearrange(xz, "b d l -> (b l) d")
    Save_Tensor(xz_for_c, 'xz_ref', output_dir)
    # 保存中间结果
    # x, z shape: (batch, d_inner, seq_len) -> (seq_len*batch, d_inner)
    x_for_c = rearrange(x, "b d l -> (b l) d")
    z_for_c = rearrange(z, "b d l -> (b l) d")
    Save_Tensor(x_for_c, 'x_ref', output_dir)
    Save_Tensor(z_for_c, 'z_ref', output_dir)
    
    # x_conv: (batch, d_inner, seq_len) -> (seq_len*batch, d_inner)
    x_conv_for_c = rearrange(x_conv, "b d l -> (b l) d")
    Save_Tensor(x_conv_for_c, 'x_conv_ref', output_dir)
    
    # dt: (batch, d_inner, seq_len) -> (seq_len*batch, d_inner)
    dt_for_c = rearrange(dt, "b d l -> (b l) d")
    Save_Tensor(dt_for_c, 'dt_ref', output_dir)
    
    # B: (batch, d_state, seq_len) -> (seq_len*batch, d_state)
    B_for_c = rearrange(B, "b dstate l -> (b l) dstate")
    Save_Tensor(B_for_c, 'B_ref', output_dir)
    
    # C: (batch, d_state, seq_len) -> (seq_len*batch, d_state)
    C_for_c = rearrange(C, "b dstate l -> (b l) dstate")
    Save_Tensor(C_for_c, 'C_ref', output_dir)
    
    # y (selective_scan输出): (batch, d_inner, seq_len) -> (seq_len*batch, d_inner)
    y_for_c = rearrange(y, "b d l -> (b l) d")
    Save_Tensor(y_for_c, 'y_ref', output_dir)
    
    # out (out_proj输出): (batch, seq_len, d_model) -> (seq_len*batch, d_model)
    out_for_c = rearrange(out, "b l d -> (b l) d")
    Save_Tensor(out_for_c, 'out_ref', output_dir)
    
    # ========== 保存双向selective scan相关数据 ==========
    # xz_flipped: (batch, d_inner*2, seq_len) -> (seq_len*batch, d_inner*2)
    xz_flipped_for_c = rearrange(xz_flipped, "b d l -> (b l) d")
    Save_Tensor(xz_flipped_for_c, 'xz_flipped_ref', output_dir)
    
    # x_b: (batch, d_inner, seq_len) -> (seq_len*batch, d_inner)
    x_b_for_c = rearrange(x_b, "b d l -> (b l) d")
    Save_Tensor(x_b_for_c, 'x_b_ref', output_dir)
    
    # x_conv_b: (batch, d_inner, seq_len) -> (seq_len*batch, d_inner)
    x_conv_b_for_c = rearrange(x_conv_b, "b d l -> (b l) d")
    Save_Tensor(x_conv_b_for_c, 'x_conv_b_ref', output_dir)
    
    # dt_b: (batch, d_inner, seq_len) -> (seq_len*batch, d_inner)
    dt_b_for_c = rearrange(dt_b, "b d l -> (b l) d")
    Save_Tensor(dt_b_for_c, 'dt_b_ref', output_dir)
    
    # B_b: (batch, d_state, seq_len) -> (seq_len*batch, d_state)
    B_b_for_c = rearrange(B_b, "b dstate l -> (b l) dstate")
    Save_Tensor(B_b_for_c, 'B_b_ref', output_dir)
    
    # C_b: (batch, d_state, seq_len) -> (seq_len*batch, d_state)
    C_b_for_c = rearrange(C_b, "b dstate l -> (b l) dstate")
    Save_Tensor(C_b_for_c, 'C_b_ref', output_dir)
    
    # y_b (反向selective_scan输出): (batch, d_inner, seq_len) -> (seq_len*batch, d_inner)
    y_b_for_c = rearrange(y_b, "b d l -> (b l) d")
    Save_Tensor(y_b_for_c, 'y_b_ref', output_dir)
    
    # y_b_flipped: (batch, d_inner, seq_len) -> (seq_len*batch, d_inner)
    y_b_flipped_for_c = rearrange(y_b_flipped, "b d l -> (b l) d")
    Save_Tensor(y_b_flipped_for_c, 'y_b_flipped_ref', output_dir)
    
    # y_combined: (batch, d_inner, seq_len) -> (seq_len*batch, d_inner)
    y_combined_for_c = rearrange(y_combined, "b d l -> (b l) d")
    Save_Tensor(y_combined_for_c, 'y_combined_ref', output_dir)
    
    print(f"\n输入张量形状: {input_tensor.shape}")
    print(f"输出张量形状: {output_tensor.shape}")
    print(f"xz张量形状: {xz.shape}")
    print(f"x张量形状: {x.shape}")
    print(f"z张量形状: {z.shape}")
    print(f"x_conv张量形状: {x_conv.shape}")
    print(f"dt张量形状: {dt.shape}")
    print(f"B张量形状: {B.shape}")
    print(f"C张量形状: {C.shape}")
    print(f"y张量形状: {y.shape}")
    print(f"out张量形状: {out.shape}")
    print(f"\n双向selective scan (bimamba_type=v2):")
    print(f"  xz_flipped张量形状: {xz_flipped.shape}")
    print(f"  x_b张量形状: {x_b.shape}")
    print(f"  x_conv_b张量形状: {x_conv_b.shape}")
    print(f"  dt_b张量形状: {dt_b.shape}")
    print(f"  B_b张量形状: {B_b.shape}")
    print(f"  C_b张量形状: {C_b.shape}")
    print(f"  y_b张量形状: {y_b.shape}")
    print(f"  y_b_flipped张量形状: {y_b_flipped.shape}")
    print(f"  y_combined张量形状: {y_combined.shape}")
    print(f"\n数据已保存到: {output_dir}")
    print("\n参数列表:")
    print(f"  in_proj_weight: {mamba_block.in_proj.weight.shape}")
    print(f"  conv1d_weight: {mamba_block.conv1d.weight.shape}")
    print(f"  conv1d_bias: {mamba_block.conv1d.bias.shape}")
    print(f"  x_proj_weight: {mamba_block.x_proj.weight.shape}")
    print(f"  dt_proj_weight: {mamba_block.dt_proj.weight.shape}")
    print(f"  dt_proj_bias: {mamba_block.dt_proj.bias.shape}")
    print(f"  A_log: {mamba_block.A_log.shape}")
    print(f"  D: {mamba_block.D.shape}")
    print(f"  out_proj_weight: {mamba_block.out_proj.weight.shape}")
    if BIMAMBA_TYPE == "v2":
        print(f"  A_b_log: {mamba_block.A_b_log.shape}")
        print(f"  conv1d_b_weight: {mamba_block.conv1d_b.weight.shape}")
        print(f"  conv1d_b_bias: {mamba_block.conv1d_b.bias.shape}")
        print(f"  x_proj_b_weight: {mamba_block.x_proj_b.weight.shape}")
        print(f"  dt_proj_b_weight: {mamba_block.dt_proj_b.weight.shape}")
        print(f"  dt_proj_b_bias: {mamba_block.dt_proj_b.bias.shape}")
        print(f"  D_b: {mamba_block.D_b.shape}")


if __name__ == "__main__":
    Main()
