from copy import copy  # 复制列表，避免原地修改
from enum import Enum, auto  # 定义枚举及自增值
from itertools import count  # 生成自增序号

from minivllm.sampling_params import SamplingParams  # 采样参数定义


class SequenceStatus(Enum):  # 序列生命周期状态
    WAITING = auto()  # 未开始处理
    RUNNING = auto()  # 正在处理
    FINISHED = auto()  # 已处理完成


class Sequence:  # 表示带生成元数据的 token 序列
    block_size = 256  # 每块 token 数量，用于缓存
    counter = count()  # 全局自增序列 ID 计数器

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):  # 用初始 tokens 与采样参数构造
        self.seq_id = next(Sequence.counter)  # 唯一序列 ID
        self.status = SequenceStatus.WAITING  # 初始状态为等待
        self.token_ids = copy(token_ids)  # 保存一份 token 列表副本
        self.last_token = token_ids[-1]  # 记录当前最后一个 token
        self.num_tokens = len(self.token_ids)  # 当前 token 总数
        self.num_prompt_tokens = len(token_ids)  # 提示部分的 token 数
        self.num_cached_tokens = 0  # 已写入 KV 缓存的 token 数
        self.block_table = []  # 逻辑块到缓存槽的映射
        self.temperature = sampling_params.temperature  # 采样温度
        self.max_tokens = sampling_params.max_tokens  # 最大生成 token 数
        self.ignore_eos = sampling_params.ignore_eos  # 是否忽略 EOS

    def __len__(self):  # 允许 len(sequence)
        return self.num_tokens  # 返回 token 总数

    def __getitem__(self, key):  # 支持下标访问
        return self.token_ids[key]  # 返回指定位置的 token

    @property
    def is_finished(self):  # 是否已完成
        return self.status == SequenceStatus.FINISHED  # 状态为 FINISHED 时完成

    @property
    def num_completion_tokens(self):  # 已生成的完成部分 token 数
        return self.num_tokens - self.num_prompt_tokens  # 总数减去提示长度

    @property
    def prompt_token_ids(self):  # 获取提示部分 tokens
        return self.token_ids[:self.num_prompt_tokens]  # 切片提示区间

    @property
    def completion_token_ids(self):  # 获取生成的完成部分 tokens
        return self.token_ids[self.num_prompt_tokens:]  # 切片完成区间

    @property
    def num_cached_blocks(self):  # 已缓存的完整块数量
        return self.num_cached_tokens // self.block_size  # 按块大小整除

    @property
    def num_blocks(self):  # 当前所需的块数量
        return (self.num_tokens + self.block_size - 1) // self.block_size  # 向上取整的块数

    @property
    def last_block_num_tokens(self):  # 最后一块中的 token 数
        return self.num_tokens - (self.num_blocks - 1) * self.block_size  # 剩余 token 数

    def block(self, i):  # 获取第 i 个块
        assert 0 <= i < self.num_blocks  # 校验块下标
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]  # 返回对应切片

    def append_token(self, token_id: int):  # 追加一个生成的 token
        self.token_ids.append(token_id)  # 放入序列
        self.last_token = token_id  # 更新最新 token
        self.num_tokens += 1  # 增加总数

    def __getstate__(self):  # 自定义序列化
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table,
                self.token_ids if self.num_completion_tokens == 0 else self.last_token)  # 保存关键状态

    def __setstate__(self, state):  # 自定义反序列化
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table = state[:-1]  # 还原核心字段
        if self.num_completion_tokens == 0:  # 若尚未生成 completion
            self.token_ids = state[-1]  # 还原完整 token 列表
        else:  # 已生成 completion 时仅保存了 last_token
            self.last_token = state[-1]  # 还原最后一个 token
