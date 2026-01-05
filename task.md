下面我们要使用GGML库来一步一步完全复现vision mamba。vision mamba包含多个计算步骤。我们将在自己实现的vision_mamba.c当中，逐步添加这些计算步骤。每添加一步，我们就需要比较当前输出结果与原始vision mamba的输出结果是否是一样的。

1. 首先第一步，写一个vision mamba python.py脚本，这个脚本调用/data1/lyk/Model/Vim-main/mamba-1p1p1/mamba_ssm/modules/mamba_simple.py当中的vision mamba，按照/data1/lyk/Model/Vim-main/vim/models_mamba.py当中vim tiny的配置，初始化一个vision mamba块。然后随机初始化参数，输入，推理得到输出结果，将参数，输入，结果保存。保存方式参考/data1/lyk/Model/Vim-main/Vim_CPU/matrix.py，然后写一个readme告诉我应该如何运行
对于测试来说，当前的配置似乎有些太大了，把d_model改成16好了

2. 在/data1/lyk/Model/Vim-main/Vim_CPU/Src目录下编写一个vision mamba.c，我们先让它只运算xz的输入投影，即一个简单的矩阵乘法。然后在/data1/lyk/Model/Vim-main/Vim_CPU/目录下编写一个test.c，它使用vision mamba.c中的前向传播函数，读取xz输入投影的结果，然后将输入，输出打印出来即可。编写make list，更新readme
我们使用GGML库来实现，所有的计算操作你都应该调用GGML库的算子
把XZ_In_Proj_Ggml名字修改成Vision Mamba，之后所有的操作都在此基础上逐步扩充
完成

3. 补充vision mamba.c，这一次我们计算A矩阵和A_b矩阵，vision mamba也使用这两个矩阵作为输出结果，以方便对比结果
你应该在vision mamba当中的struct ggml_tensor* Vision_Mamba(
    struct ggml_context* ctx,
    struct ggml_tensor* input,
    struct ggml_tensor* in_proj_weight
)里面进行扩充A矩阵的运算，因为这也是vision mamba计算的一部分,测试用例也应该在原来的基础上修改
完成

4. 我们来继续实现vision mamba,仍然在原来的基础上继续进行扩充，首先，将x和z进行切分，分别得到x与z.这也是vision mamba计算的一部分,测试用例也应该在原来的基础上修改
完成

5. 继续实现vision mamba，仍然在原来的基础上继续进行扩充，这次将x进行卷积，按照x = self.act(self.conv1d(x)[..., :seqlen])的方式进行计算。同样的，测试用例也应该在原来的基础上修改。
检查当前的conv1d实现，查看是否存在什么问题
完成

6. 现在，我要求你严格参考/data1/lyk/Model/Vim-main/Test/causal_conv.c的实现来实现因果卷积
完成

7.  继续实现vision mamba，仍然在原来的基础上继续进行扩充，这次我们前进一大步，使用GGML实现以下内容
x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))  # (bl d)
dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
dt = self.dt_proj.weight @ dt.t()
dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
assert self.activation in ["silu", "swish"]同样的，测试用例也应该在原来的基础上修改。
完成

8. 继续实现vision mamba，仍然再原来的基础上继续进行扩充，这次我们实现最关键的selective scan操作。你需要完成以下任务：
- 按照selective scan操作，编写一个selective scan.c和.h文件，实现下面的selective scan操作。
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
        if y.is_complex():
            y = y.real * 2
        ys.append(y)
    y = torch.stack(ys, dim=2) # (batch dim L)
    out = y if D is None else y + u * rearrange(D, "d -> d 1")

- 在vision mamba.c当中使用此selective scan操作，完成selective scan计算
- 完善test.c等测试文件，测试selective scan的准确性
当前实现的selective scan存在一些问题，C:\workspace\Workspace\Workspace\mamba-minimal\ggml\src\ggml-cpu\ops.cpp参考这个当中ggml_compute_forward_ssm_scan_f32的实现，自行实现，不要直接用他的，参考他的实现方式，重新实现selective scan以及修改相应文件
完成

9. 我对于当前的selective scan仍然不满意，参考/data1/lyk/Model/Vim-main/Src/selective_scan.c这里重新实现selective scan
完成

10. 完成最后一步，y的映射。仍然再原来的基础上继续进行扩充，并且完善测试文件
完成

11. 现在我们想更进一步，测试双向的检测。完成下面的任务：
    - 首先把use fast path设置为true，这样就能走双向selective scan了
    - 在vision mamba.c当中，实现一个flip函数，实现xz.flip([-1])
    - 计算D_b，并且修改test.c，比较它和原始的vision mamba的区别
完成

12. 双向相比单项，其实就是多了一个反转xz的操作，然后多调用一次selective scan操作，然后输出y的时候再结合以下。现在你来把最后这部分实现了。
完成

13.  现在按照vim tiny的配置来设置我们的实验，也就是把dmodel这些设置成vim tiny的配置。然后在test.c当中增加一项测试内容，先预热，然后推理十次，测试平均推理一次的时间长度。
完成

14. 当前的verify配置不对，把它修改正确
完成

15. 现在我们已经确保vision mamba c当中的结果是准确的了，那么接下来完成下面的任务：
- 清理掉不相关的内容。首先就是为了确认输出结果的struct Vision_Mamba_Output output结构体，这个东西已经不需要了，最终结果输出最终的tensor即可，并且中间的冗余内容也全部清理掉。
- 编写一个vision mamba output.c，按照tiny vim的配置读取权重，然后将结果输出并保存以备进行对比。同样的，也需要测试其推理时间
完成

16. 更新verify.py，使用vision mamba output的输出结果与原始结果进行对比，分析其相关性
完成

17. 当前vision mamba output的输出结果全部是0，存在问题，分析实现逻辑，修改错误
完成

18. 