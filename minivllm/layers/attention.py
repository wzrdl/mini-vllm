import torch  # 张量库
from torch import nn  # 神经网络模块
import triton  # Triton 内核
import triton.language as tl  # Triton 语言

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache  # FlashAttention 接口
from minivllm.utils.context import get_context  # 上下文管理


@triton.jit  # 编译为 Triton 内核
def store_kvcache_kernel(
    key_ptr,  # key 指针
    key_stride,  # key 步长
    value_ptr,  # value 指针
    value_stride,  # value 步长
    k_cache_ptr,  # k 缓存指针
    v_cache_ptr,  # v 缓存指针
    slot_mapping_ptr,  # 槽位映射指针
    D: tl.constexpr,  # 展平后的维度常量
):
    idx = tl.program_id(0)  # 当前程序索引
    slot = tl.load(slot_mapping_ptr + idx)  # 读取槽位
    if slot == -1: return  # 无效槽位直接返回
    key_offsets = idx * key_stride + tl.arange(0, D)  # key 偏移
    value_offsets = idx * value_stride + tl.arange(0, D)  # value 偏移
    key = tl.load(key_ptr + key_offsets)  # 加载 key
    value = tl.load(value_ptr + value_offsets)  # 加载 value
    cache_offsets = slot * D + tl.arange(0, D)  # 缓存偏移
    tl.store(k_cache_ptr + cache_offsets, key)  # 写入 k 缓存
    tl.store(v_cache_ptr + cache_offsets, value)  # 写入 v 缓存


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):  # 封装 KV 缓存写入
    N, num_heads, head_dim = key.shape  # 读取形状
    D = num_heads * head_dim  # 展平维度
    assert key.stride(-1) == 1 and value.stride(-1) == 1  # 确保最后一维连续
    assert key.stride(1) == head_dim and value.stride(1) == head_dim  # 确保头维度步长正确
    assert k_cache.stride(1) == D and v_cache.stride(1) == D  # 缓存步长校验
    assert slot_mapping.numel() == N  # 槽位数量匹配
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)  # 启动 Triton 内核


class Attention(nn.Module):  # 注意力模块

    def __init__(
        self,
        num_heads,  # 注意力头数
        head_dim,  # 每头维度
        scale,  # softmax 缩放
        num_kv_heads,  # KV 头数
    ):
        super().__init__()  # 父类构造
        self.num_heads = num_heads  # 保存头数
        self.head_dim = head_dim  # 保存头维
        self.scale = scale  # 保存缩放
        self.num_kv_heads = num_kv_heads  # 保存 KV 头数
        self.k_cache = self.v_cache = torch.tensor([])  # 默认空缓存

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):  # 前向注意力
        context = get_context()  # 获取上下文
        k_cache, v_cache = self.k_cache, self.v_cache  # 缓存引用
        if k_cache.numel() and v_cache.numel():  # 缓存已分配
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)  # 写入新 KV
        if context.is_prefill:  # 预填阶段
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache  # 直接使用缓存
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)  # 变长 FlashAttn
        else:    # decode
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)  # 解码时带缓存的 FlashAttn
        return o  # 返回注意力输出
