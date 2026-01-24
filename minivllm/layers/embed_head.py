import torch  # 张量库
from torch import nn  # 神经网络模块
import torch.nn.functional as F  # 常用函数接口
import torch.distributed as dist  # 分布式通信

from minivllm.utils.context import get_context  # 获取上下文信息


class VocabParallelEmbedding(nn.Module):  # 词表并行嵌入

    def __init__(
        self,
        num_embeddings: int,  # 词表大小
        embedding_dim: int,  # 向量维度
    ):
        super().__init__()  # 父类构造
        self.tp_rank = dist.get_rank()  # 当前并行 rank
        self.tp_size = dist.get_world_size()  # 并行总数
        assert num_embeddings % self.tp_size == 0  # 词表可均分
        self.num_embeddings = num_embeddings  # 总词表大小
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size  # 每份大小
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank  # 当前 shard 起点
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition  # 当前 shard 终点
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))  # shard 权重
        self.weight.weight_loader = self.weight_loader  # 绑定加载器

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):  # 加载 shard 权重
        param_data = param.data  # 目标数据
        shard_size = param_data.size(0)  # shard 大小
        start_idx = self.tp_rank * shard_size  # shard 起始
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)  # 切片对应分片
        param_data.copy_(loaded_weight)  # 拷贝

    def forward(self, x: torch.Tensor):  # 前向嵌入
        if self.tp_size > 1:  # 分布式场景
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)  # 属于本 shard 的掩码
            x = mask * (x - self.vocab_start_idx)  # 偏移索引并屏蔽非本 shard
        y = F.embedding(x, self.weight)  # 查表嵌入
        if self.tp_size > 1:  # 分布式汇聚
            y = mask.unsqueeze(1) * y  # 非本 shard 的置零
            dist.all_reduce(y)  # 全部求和聚合
        return y  # 返回嵌入


class ParallelLMHead(VocabParallelEmbedding):  # 词表并行输出头

    def __init__(
        self,
        num_embeddings: int,  # 词表大小
        embedding_dim: int,  # 向量维度
        bias: bool = False,  # 不支持 bias
    ):
        assert not bias  # 保持无偏置
        super().__init__(num_embeddings, embedding_dim)  # 调用父类

    def forward(self, x: torch.Tensor):  # 前向计算 logits
        context = get_context()  # 获取上下文
        if context.is_prefill:  # 预填阶段
            last_indices = context.cu_seqlens_q[1:] - 1  # 每序列最后位置
            x = x[last_indices].contiguous()  # 取最后 token 隐状态
        logits = F.linear(x, self.weight)  # 线性映射到词表维
        if self.tp_size > 1:  # 分布式聚合 logits
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None  # root 收集
            dist.gather(logits, all_logits, 0)  # 聚合各分片
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None  # 拼接完整 logits（仅 rank0）
        return logits  # 返回 logits（多卡仅 rank0 有效）
