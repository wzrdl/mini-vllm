import torch  # 张量运算
from torch import nn  # 神经网络基类


class Sampler(nn.Module):  # 采样器

    def __init__(self):  # 初始化
        super().__init__()  # 调用父类

    @torch.compile  # 编译优化
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):  # 前向采样
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))  # 按温度缩放 logits
        probs = torch.softmax(logits, dim=-1)  # 计算概率
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)  # Gumbel 近似采样
        return sample_tokens  # 返回采样 token
