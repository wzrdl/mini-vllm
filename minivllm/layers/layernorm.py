import torch  # 张量库
from torch import nn  # 神经网络模块


class RMSNorm(nn.Module):  # RMS 归一化

    def __init__(
        self,
        hidden_size: int,  # 隐层维度
        eps: float = 1e-6,  # 数值稳定项
    ) -> None:
        super().__init__()  # 父类构造
        self.eps = eps  # 保存 eps
        self.weight = nn.Parameter(torch.ones(hidden_size))  # 可训练缩放因子

    @torch.compile  # 编译加速
    def rms_forward(
        self,
        x: torch.Tensor,  # 输入张量
    ) -> torch.Tensor:
        orig_dtype = x.dtype  # 记录原始 dtype
        x = x.float()  # 转为 float 计算
        var = x.pow(2).mean(dim=-1, keepdim=True)  # 计算均方
        x.mul_(torch.rsqrt(var + self.eps))  # 归一化
        x = x.to(orig_dtype).mul_(self.weight)  # 转回 dtype 并缩放
        return x  # 返回输出

    @torch.compile  # 编译加速
    def add_rms_forward(
        self,
        x: torch.Tensor,  # 输入张量
        residual: torch.Tensor,  # 残差
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype  # 原始 dtype
        x = x.float().add_(residual.float())  # 累加残差
        residual = x.to(orig_dtype)  # 保存残差副本
        var = x.pow(2).mean(dim=-1, keepdim=True)  # 计算均方
        x.mul_(torch.rsqrt(var + self.eps))  # 归一化
        x = x.to(orig_dtype).mul_(self.weight)  # 转回并缩放
        return x, residual  # 返回归一化结果与残差

    def forward(
        self,
        x: torch.Tensor,  # 输入
        residual: torch.Tensor | None = None,  # 可选残差
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:  # 无残差
            return self.rms_forward(x)  # 直接归一化
        else:  # 有残差
            return self.add_rms_forward(x, residual)  # 先加残差再归一化
