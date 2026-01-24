from collections import deque  # 双端队列

from minivllm.config import Config  # 配置
from minivllm.engine.sequence import Sequence, SequenceStatus  # 序列与状态
from minivllm.engine.block_manager import BlockManager  # 块管理


class Scheduler:  # 调度器

    def __init__(self, config: Config):  # 初始化
        self.max_num_seqs = config.max_num_seqs  # 最大序列数
        self.max_num_batched_tokens = config.max_num_batched_tokens  # 最大 batch token 数
        self.eos = config.eos  # EOS id
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)  # 块管理器
        self.waiting: deque[Sequence] = deque()  # 等待队列
        self.running: deque[Sequence] = deque()  # 运行队列
        # 这两个队列都是用来处理requests
    def is_finished(self):  # 判断是否全部完成
        return not self.waiting and not self.running  # 两队列皆空

    def add(self, seq: Sequence):  # 添加请求
        self.waiting.append(seq)  # 加入等待

    def schedule(self) -> tuple[list[Sequence], bool]:  # 调度一次
        # prefill
        scheduled_seqs = []  # 已选序列
        num_seqs = 0  # 计数
        num_batched_tokens = 0  # 本次 token 数
        while self.waiting and num_seqs < self.max_num_seqs:  # 尝试填充 prefill
            seq = self.waiting[0]  # 查看队首
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):  # 超限或不可分配
                break  # 停止选择
            num_seqs += 1  # 计数+1
            self.block_manager.allocate(seq)  # 分配块
            num_batched_tokens += len(seq) - seq.num_cached_tokens  # 累计未缓存 token
            seq.status = SequenceStatus.RUNNING  # 状态置运行
            self.waiting.popleft()  # 移出等待
            self.running.append(seq)  # 加入运行
            scheduled_seqs.append(seq)  # 记录
        if scheduled_seqs:  # 若有 prefill
            return scheduled_seqs, True  # 返回并标记 prefill

        # decode
        while self.running and num_seqs < self.max_num_seqs:  # 处理解码阶段
            seq = self.running.popleft()  # 取队首
            while not self.block_manager.can_append(seq):  # 若无法追加
                if self.running:  # 还有其它运行
                    self.preempt(self.running.pop())  # 抢占最后一个运行
                else:  # 只剩自己
                    self.preempt(seq)  # 抢占自身
                    break  # 退出
            else:  # 可以追加
                num_seqs += 1  # 计数+1
                self.block_manager.may_append(seq)  # 处理块追加/哈希
                scheduled_seqs.append(seq)  # 记录
        assert scheduled_seqs  # 解码时必须调度到
        self.running.extendleft(reversed(scheduled_seqs))  # 保持顺序回填运行队列
        return scheduled_seqs, False  # 返回并标记解码

    def preempt(self, seq: Sequence):  # 抢占并回收
        seq.status = SequenceStatus.WAITING  # 状态回退
        self.block_manager.deallocate(seq)  # 释放块
        self.waiting.appendleft(seq)  # 放回等待队首

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:  # 后处理生成结果
        for seq, token_id in zip(seqs, token_ids):  # 遍历每个序列与 token
            seq.append_token(token_id)  # 追加 token
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:  # EOS 或达上限
                seq.status = SequenceStatus.FINISHED  # 标记完成
                self.block_manager.deallocate(seq)  # 释放块
                self.running.remove(seq)  # 从运行移除
