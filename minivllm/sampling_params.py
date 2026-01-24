from dataclasses import dataclass  # dataclass 用于简化参数容器


@dataclass  # 采样参数定义
class SamplingParams:
    temperature: float = 1.0  # 温度系数
    max_tokens: int = 64  # 最大生成 token 数
    ignore_eos: bool = False  # 是否忽略 EOS

    def __post_init__(self):  # 初始化校验
        assert self.temperature > 1e-10, "greedy sampling is not permitted"  # 防止温度过低导致贪心
