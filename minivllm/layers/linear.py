import torch  # 张量库
from torch import nn  # 神经网络模块
import torch.nn.functional as F  # 常用线性等函数
import torch.distributed as dist  # 分布式通信


def divide(numerator, denominator):  # 整除并断言
    assert numerator % denominator == 0  # 确保可整除
    return numerator // denominator  # 返回整除结果


class LinearBase(nn.Module):  # 线性层基础类

    def __init__(
        self,
        input_size: int,  # 输入维度
        output_size: int,  # 输出维度
        bias: bool = False,  # 是否使用偏置
        tp_dim: int | None = None,  # 并行切分维度
    ):
        super().__init__()  # 父类构造
        self.tp_dim = tp_dim  # 记录切分维度
        self.tp_rank = dist.get_rank()  # 当前 rank
        self.tp_size = dist.get_world_size()  # 并行数
        self.weight = nn.Parameter(torch.empty(output_size, input_size))  # 权重参数
        self.weight.weight_loader = self.weight_loader  # 绑定加载器
        if bias:  # 需要偏置
            self.bias = nn.Parameter(torch.empty(output_size))  # 偏置参数
            self.bias.weight_loader = self.weight_loader  # 绑定加载器
        else:  # 不使用偏置
            self.register_parameter("bias", None)  # 注册空参数

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向接口
        raise NotImplementedError  # 由子类实现


class ReplicatedLinear(LinearBase):  # 全量复制的线性层

    def __init__(
        self,
        input_size: int,  # 输入维度
        output_size: int,  # 输出维度
        bias: bool = False,  # 是否偏置
    ):
        super().__init__(input_size, output_size, bias)  # 调用基类

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):  # 权重加载
        param.data.copy_(loaded_weight)  # 直接复制

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        return F.linear(x, self.weight, self.bias)  # 常规线性


class ColumnParallelLinear(LinearBase):  # 列并行线性层

    def __init__(
        self,
        input_size: int,  # 输入维度
        output_size: int,  # 输出维度
        bias: bool = False,  # 是否偏置
    ):
        tp_size = dist.get_world_size()  # 并行数
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)  # 切分输出维度

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):  # 权重加载
        param_data = param.data  # 当前分片参数
        shard_size = param_data.size(self.tp_dim)  # 分片大小
        start_idx = self.tp_rank * shard_size  # 分片起点
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)  # 取对应切片
        param_data.copy_(loaded_weight)  # 拷贝

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        return F.linear(x, self.weight, self.bias)  # 线性运算


class MergedColumnParallelLinear(ColumnParallelLinear):  # 多头合并列并行

    def __init__(
        self,
        input_size: int,  # 输入维度
        output_sizes: list[int],  # 各段输出维度列表
        bias: bool = False,  # 是否偏置
    ):
        self.output_sizes = output_sizes  # 保存各段大小
        super().__init__(input_size, sum(output_sizes), bias)  # 总输出切分

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):  # 按段加载
        param_data = param.data  # 当前分片参数
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size  # 目标段偏移
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size  # 目标段大小
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)  # 取段内分片
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]  # 取对应 rank 分片
        param_data.copy_(loaded_weight)  # 拷贝


class QKVParallelLinear(ColumnParallelLinear):  # Q/K/V 列并行线性

    def __init__(
        self,
        hidden_size: int,  # 隐层维度
        head_size: int,  # 每头维度
        total_num_heads: int,  # 总注意力头数
        total_num_kv_heads: int | None = None,  # 总 KV 头数
        bias: bool = False,  # 是否偏置
    ):
        tp_size = dist.get_world_size()  # 并行数
        total_num_kv_heads = total_num_kv_heads or total_num_heads  # 默认与总头数一致
        self.head_size = head_size  # 记录头维度
        self.num_heads = divide(total_num_heads, tp_size)  # 本 rank 头数
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)  # 本 rank KV 头数
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size  # 输出维度
        super().__init__(hidden_size, output_size, bias)  # 基类初始化

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):  # 针对 q/k/v 加载
        param_data = param.data  # 当前参数分片
        assert loaded_shard_id in ["q", "k", "v"]  # 校验标识
        if loaded_shard_id == "q":  # Q 权重
            shard_size = self.num_heads * self.head_size  # Q 分片大小
            shard_offset = 0  # 偏移
        elif loaded_shard_id == "k":  # K 权重
            shard_size = self.num_kv_heads * self.head_size  # K 大小
            shard_offset = self.num_heads * self.head_size  # 偏移到 K 区域
        else:  # V 权重
            shard_size = self.num_kv_heads * self.head_size  # V 大小
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size  # 偏移到 V 区域
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)  # 取对应分片
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]  # 取 rank 对应切片
        param_data.copy_(loaded_weight)  # 拷贝


class RowParallelLinear(LinearBase):  # 行并行线性层

    def __init__(
        self,
        input_size: int,  # 输入维度
        output_size: int,  # 输出维度
        bias: bool = False,  # 是否偏置
    ):
        tp_size = dist.get_world_size()  # 并行数
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)  # 切分输入维度

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):  # 权重加载
        param_data = param.data  # 当前参数分片
        shard_size = param_data.size(self.tp_dim)  # 分片大小
        start_idx = self.tp_rank * shard_size  # 起始索引
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)  # 取对应切片
        param_data.copy_(loaded_weight)  # 拷贝

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)  # 仅 rank0 使用偏置
        if self.tp_size > 1:  # 多卡需归并
            dist.all_reduce(y)  # 聚合求和
        return y  # 返回输出
