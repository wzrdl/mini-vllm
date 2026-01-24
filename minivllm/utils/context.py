from dataclasses import dataclass  # 简化数据容器定义
import torch  # 处理序列元数据的张量库


@dataclass  # 轻量运行时上下文容器
class Context:
    is_prefill: bool = False  # 是否处于预填充阶段
    cu_seqlens_q: torch.Tensor | None = None  # query 累积序列长度
    cu_seqlens_k: torch.Tensor | None = None  # key 累积序列长度
    max_seqlen_q: int = 0  # batch 中最大 query 序列长度
    max_seqlen_k: int = 0  # batch 中最大 key 序列长度
    slot_mapping: torch.Tensor | None = None  # token 到缓存槽的映射
    context_lens: torch.Tensor | None = None  # 各序列的上下文长度
    block_tables: torch.Tensor | None = None  # KV 缓存块表

_CONTEXT = Context()  # 模块级单例上下文

def get_context():  # 获取当前上下文
    return _CONTEXT  # 返回共享实例

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):  # 设置上下文
    global _CONTEXT  # 使用模块级单例
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)  # 以新值替换

def reset_context():  # 重置上下文
    global _CONTEXT  # 使用模块级单例
    _CONTEXT = Context()  # 恢复为默认值
