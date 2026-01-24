import os  # 标准库，进行文件系统检查
from dataclasses import dataclass  # dataclass 装饰器，自动生成样板代码
from transformers import AutoConfig  # HuggingFace 配置加载器


@dataclass  # 将 Config 定义为数据类，便于初始化与展示
class Config:  # 存放模型与运行时配置
    model: str  # 模型路径或标识
    max_num_batched_tokens: int = 16384  # 单个 batch 的最大 token 数
    max_num_seqs: int = 512  # 单个 batch 的最大序列数
    max_model_len: int = 4096  # 最大上下文长度
    gpu_memory_utilization: float = 0.9  # GPU 显存利用率上限
    tensor_parallel_size: int = 1  # 张量并行度
    enforce_eager: bool = False  # 是否强制使用 eager 模式
    hf_config: AutoConfig | None = None  # 已加载的 HuggingFace 配置对象
    eos: int = -1  # 自定义 EOS token id
    kvcache_block_size: int = 256  # KV cache 块大小
    num_kvcache_blocks: int = -1  # KV cache 块数量（-1 自动推断）

    def __post_init__(self):  # 初始化后校验并派生字段
        assert os.path.isdir(self.model)  # 确认模型路径存在
        assert self.kvcache_block_size % 256 == 0  # KV 块大小需为 256 的倍数
        assert 1 <= self.tensor_parallel_size <= 8  # 限定张量并行度范围
        self.hf_config = AutoConfig.from_pretrained(self.model)  # 加载 HF 配置
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)  # 上下文长度不超过模型上限
        assert self.max_num_batched_tokens >= self.max_model_len  # batch 容量需覆盖最大上下文
