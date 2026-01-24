import torch  # 张量库
from torch import nn  # 神经网络模块
import torch.distributed as dist  # 分布式通信
from transformers import Qwen3Config  # Qwen3 配置

from minivllm.layers.activation import SiluAndMul  # 自定义激活
from minivllm.layers.attention import Attention  # 注意力模块
from minivllm.layers.layernorm import RMSNorm  # RMSNorm
from minivllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear  # 并行线性层
from minivllm.layers.rotary_embedding import get_rope  # 旋转位置编码
from minivllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead  # 词表并行嵌入/输出


class Qwen3Attention(nn.Module):  # 自注意力层

    def __init__(
        self,
        hidden_size: int,  # 隐层维度
        num_heads: int,  # 总注意力头数
        num_kv_heads: int,  # 总 KV 头数
        max_position: int = 4096 * 32,  # 最大位置
        head_dim: int | None = None,  # 每头维度
        rms_norm_eps: float = 1e-06,  # RMSNorm eps
        qkv_bias: bool = False,  # QKV 是否带偏置
        rope_theta: float = 10000,  # RoPE 基频
        rope_scaling: tuple | None = None,  # RoPE 缩放
    ) -> None:
        super().__init__()  # 父类构造
        tp_size = dist.get_world_size()  # 并行大小
        self.total_num_heads = num_heads  # 总头数
        assert self.total_num_heads % tp_size == 0  # 可均分
        self.num_heads = self.total_num_heads // tp_size  # 本 rank 头数
        self.total_num_kv_heads = num_kv_heads  # 总 KV 头数
        assert self.total_num_kv_heads % tp_size == 0  # 可均分
        self.num_kv_heads = self.total_num_kv_heads // tp_size  # 本 rank KV 头数
        self.head_dim = head_dim or hidden_size // self.total_num_heads  # 头维
        self.q_size = self.num_heads * self.head_dim  # 本 rank Q 维
        self.kv_size = self.num_kv_heads * self.head_dim  # 本 rank K/V 维
        self.scaling = self.head_dim ** -0.5  # 缩放因子
        self.qkv_bias = qkv_bias  # 是否偏置

        self.qkv_proj = QKVParallelLinear(  # QKV 投影
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(  # 输出投影
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        self.rotary_emb = get_rope(  # RoPE 编码
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        self.attn = Attention(  # FlashAttention 包装
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:  # 无偏置时使用 RMSNorm
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)  # Q 归一化
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)  # K 归一化

    def forward(  # 前向
        self,
        positions: torch.Tensor,  # 位置索引
        hidden_states: torch.Tensor,  # 隐状态
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)  # QKV 投影
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)  # 切分 Q/K/V
        q = q.view(-1, self.num_heads, self.head_dim)  # 重塑 Q
        k = k.view(-1, self.num_kv_heads, self.head_dim)  # 重塑 K
        v = v.view(-1, self.num_kv_heads, self.head_dim)  # 重塑 V
        if not self.qkv_bias:  # 无偏置需归一化
            q = self.q_norm(q)  # 归一化 Q
            k = self.k_norm(k)  # 归一化 K
        q, k = self.rotary_emb(positions, q, k)  # 应用 RoPE
        o = self.attn(q, k, v)  # FlashAttention
        output = self.o_proj(o.flatten(1, -1))  # 输出投影
        return output  # 返回结果


class Qwen3MLP(nn.Module):  # 前馈网络

    def __init__(
        self,
        hidden_size: int,  # 隐层维度
        intermediate_size: int,  # 中间层维度
        hidden_act: str,  # 激活函数
    ) -> None:
        super().__init__()  # 父类构造
        self.gate_up_proj = MergedColumnParallelLinear(  # 双路上投
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(  # 下投
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"  # 当前仅支持 SiLU
        self.act_fn = SiluAndMul()  # 激活 + 乘法

    def forward(self, x):  # 前向
        gate_up = self.gate_up_proj(x)  # 上投得到两路
        x = self.act_fn(gate_up)  # 激活并逐元素乘
        x = self.down_proj(x)  # 下投回隐层维
        return x  # 返回


class Qwen3DecoderLayer(nn.Module):  # 解码层

    def __init__(
        self,
        config: Qwen3Config,  # 配置
    ) -> None:
        super().__init__()  # 父类构造
        self.self_attn = Qwen3Attention(  # 自注意力
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(  # 前馈
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # 输入层归一化
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # 注意力后归一化

    def forward(  # 前向
        self,
        positions: torch.Tensor,  # 位置
        hidden_states: torch.Tensor,  # 输入隐状态
        residual: torch.Tensor | None,  # 残差
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:  # 首层
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states  # 归一化并保存残差
        else:  # 非首层
            hidden_states, residual = self.input_layernorm(hidden_states, residual)  # 融合残差再归一化
        hidden_states = self.self_attn(positions, hidden_states)  # 自注意力
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)  # 注意力后归一化
        hidden_states = self.mlp(hidden_states)  # 前馈
        return hidden_states, residual  # 返回新隐状态与残差


class Qwen3Model(nn.Module):  # 解码器模型

    def __init__(
        self,
        config: Qwen3Config,  # 配置
    ) -> None:
        super().__init__()  # 父类构造
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)  # 词嵌入
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])  # 多层解码
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # 最终归一化

    def forward(  # 前向
        self,
        input_ids: torch.Tensor,  # 输入 token
        positions: torch.Tensor,  # 位置
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)  # 词嵌入
        residual = None  # 初始无残差
        for layer in self.layers:  # 逐层
            hidden_states, residual = layer(positions, hidden_states, residual)  # 更新隐状态与残差
        hidden_states, _ = self.norm(hidden_states, residual)  # 最终归一化并合并残差
        return hidden_states  # 返回隐状态


class Qwen3ForCausalLM(nn.Module):  # 因果语言模型
    packed_modules_mapping = {  # 权重名称映射
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config  # 配置
    ) -> None:
        super().__init__()  # 父类构造
        self.model = Qwen3Model(config)  # 主体模型
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)  # 输出头
        if config.tie_word_embeddings:  # 权重共享
            self.lm_head.weight.data = self.model.embed_tokens.weight.data  # 绑定同一权重

    def forward(  # 前向
        self,
        input_ids: torch.Tensor,  # 输入 token
        positions: torch.Tensor,  # 位置
    ) -> torch.Tensor:
        return self.model(input_ids, positions)  # 返回隐状态

    def compute_logits(  # 计算 logits
        self,
        hidden_states: torch.Tensor,  # 隐状态
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)  # 映射到词表 logits
