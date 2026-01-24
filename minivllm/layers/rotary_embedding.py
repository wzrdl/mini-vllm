from functools import lru_cache  # 缓存装饰器
import torch  # 张量库
from torch import nn  # 神经网络模块


def apply_rotary_emb(  # 应用旋转位置编码
    x: torch.Tensor,  # 输入张量
    cos: torch.Tensor,  # 余弦项
    sin: torch.Tensor,  # 正弦项
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)  # 按最后维度分成两半
    y1 = x1 * cos - x2 * sin  # 旋转变换前半
    y2 = x2 * cos + x1 * sin  # 旋转变换后半
    return torch.cat((y1, y2), dim=-1).to(x.dtype)  # 合并并转回原 dtype


class RotaryEmbedding(nn.Module):  # 旋转位置编码模块

    def __init__(
        self,
        head_size: int,  # 每头维度
        rotary_dim: int,  # 参与旋转的维度
        max_position_embeddings: int,  # 最大位置
        base: float,  # 基础频率
    ) -> None:
        super().__init__()  # 父类构造
        self.head_size = head_size  # 记录头维度
        assert rotary_dim == head_size  # 当前实现要求相等
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))  # 逆频率
        t = torch.arange(max_position_embeddings, dtype=torch.float)  # 位置索引
        freqs = torch.einsum("i,j -> ij", t, inv_freq)  # 位置与频率外积
        cos = freqs.cos()  # 余弦表
        sin = freqs.sin()  # 正弦表
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)  # 拼接缓存并扩展维度
        self.register_buffer("cos_sin_cache", cache, persistent=False)  # 注册缓冲区

    @torch.compile  # 编译优化
    def forward(
        self,
        positions: torch.Tensor,  # 位置索引
        query: torch.Tensor,  # query 张量
        key: torch.Tensor,  # key 张量
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]  # 取对应位置的 cos/sin
        cos, sin = cos_sin.chunk(2, dim=-1)  # 拆分 cos 与 sin
        query = apply_rotary_emb(query, cos, sin)  # 旋转编码 query
        key = apply_rotary_emb(key, cos, sin)  # 旋转编码 key
        return query, key  # 返回编码后的张量


@lru_cache(1)  # 缓存单实例
def get_rope(
    head_size: int,  # 头维度
    rotary_dim: int,  # 旋转维度
    max_position: int,  # 最大位置
    base: float,  # 基频
    rope_scaling: dict | None = None,  # 暂不支持缩放
):
    assert rope_scaling is None  # 当前不支持 rope_scaling
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)  # 创建实例
    return rotary_emb  # 返回共享实例
