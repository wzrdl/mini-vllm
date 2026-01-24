import torch  # 张量库
from torch import nn  # 神经网络模块
import torch.nn.functional as F  # 常用函数接口


class SiluAndMul(nn.Module):  # SiLU 激活后乘法

    def __init__(self):  # 初始化
        super().__init__()  # 父类构造

    @torch.compile  # 编译加速
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向计算
        x, y = x.chunk(2, -1)  # 拆成两半
        return F.silu(x) * y  # SiLU(x) 与另一半逐元素相乘
