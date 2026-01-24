from collections import deque  # 双端队列用于管理空闲块
import xxhash  # 高速哈希库
import numpy as np  # 数组处理，用于将 tokens 转字节

from minivllm.engine.sequence import Sequence  # 序列定义


class Block:  # 表示一个 KV 缓存块

    def __init__(self, block_id):  # 初始化块
        self.block_id = block_id  # 块唯一 ID
        self.ref_count = 0  # 引用计数
        self.hash = -1  # 块内容哈希
        self.token_ids = []  # 保存的 token 列表

    def update(self, hash: int, token_ids: list[int]):  # 更新块内容与哈希
        self.hash = hash  # 记录哈希
        self.token_ids = token_ids  # 记录 tokens

    def reset(self):  # 重置块状态
        self.ref_count = 1  # 初始化引用计数为 1
        self.hash = -1  # 清空哈希
        self.token_ids = []  # 清空 tokens


class BlockManager:  # 管理所有块的分配与复用

# 这里相当于使用了一个双端队列来管理块的分配与复用
# free_block_ids 是空闲块的队列，used_block_ids 是已使用块的集合

    def __init__(self, num_blocks: int, block_size: int):  # 构造管理器
        self.block_size = block_size  # 每块大小
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]  # 预创建所有块
        self.hash_to_block_id: dict[int, int] = dict()  # 哈希到块 ID 映射
        self.free_block_ids: deque[int] = deque(range(num_blocks))  # 空闲块 ID 队列
        self.used_block_ids: set[int] = set()  # 已使用块 ID 集合

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):  # 计算块哈希
        h = xxhash.xxh64()  # 创建哈希器
        if prefix != -1:  # 如有前缀哈希则拼接
            h.update(prefix.to_bytes(8, "little"))  # 追加前缀字节
        h.update(np.array(token_ids).tobytes())  # 追加 token 字节序列
        return h.intdigest()  # 返回整数哈希

    def _allocate_block(self, block_id: int) -> Block:  # 内部：分配指定块
        block = self.blocks[block_id]  # 获取块实例
        assert block.ref_count == 0  # 确保未被引用
        block.reset()  # 重置块
        self.free_block_ids.remove(block_id)  # 从空闲队列移除
        self.used_block_ids.add(block_id)  # 加入已用集合
        return self.blocks[block_id]  # 返回块

    def _deallocate_block(self, block_id: int) -> Block:  # 内部：回收块
        assert self.blocks[block_id].ref_count == 0  # 确保引用为 0
        self.used_block_ids.remove(block_id)  # 从已用集合移除
        self.free_block_ids.append(block_id)  # 放回空闲队列

    def can_allocate(self, seq: Sequence) -> bool:  # 判断是否可为序列分配块
        return len(self.free_block_ids) >= seq.num_blocks  # 空闲块数需足够

    def allocate(self, seq: Sequence):  # 为序列分配并复用块
        assert not seq.block_table  # 确保未已有块表
        h = -1  # 当前哈希前缀
        cache_miss = False  # 是否缓存未命中
        for i in range(seq.num_blocks):  # 遍历每个逻辑块
            token_ids = seq.block(i)  # 获取块内 tokens
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1  # 完整块则链式哈希
            block_id = self.hash_to_block_id.get(h, -1)  # 查询是否有缓存块
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:  # 无匹配或内容不同
                cache_miss = True  # 标记未命中
            if cache_miss:  # 未命中则新分配
                block_id = self.free_block_ids[0]  # 取一个空闲块
                block = self._allocate_block(block_id)  # 分配块
            else:  # 命中则复用
                seq.num_cached_tokens += self.block_size  # 增加缓存计数
                if block_id in self.used_block_ids:  # 块已被使用
                    block = self.blocks[block_id]  # 获取块
                    block.ref_count += 1  # 引用 +1
                else:  # 缓存存在但未使用
                    block = self._allocate_block(block_id)  # 分配块
            if h != -1:  # 若有哈希值
                block.update(h, token_ids)  # 更新块内容与哈希
                self.hash_to_block_id[h] = block_id  # 记录哈希映射
            seq.block_table.append(block_id)  # 记录块 ID 到序列表

    def deallocate(self, seq: Sequence):  # 释放序列占用的块
        for block_id in reversed(seq.block_table):  # 反向遍历块表
            block = self.blocks[block_id]  # 获取块
            block.ref_count -= 1  # 引用计数减一
            if block.ref_count == 0:  # 无引用时释放
                self._deallocate_block(block_id)  # 回收块
        seq.num_cached_tokens = 0  # 清空缓存计数
        seq.block_table.clear()  # 清空块表

    # 这里因为是decode阶段，token是一个一个追加的，所以需要判断是否是第一个token就行了
    def can_append(self, seq: Sequence) -> bool:  # 判断是否有空闲块可追加
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)  # 若需新块则需至少一块空闲

    def may_append(self, seq: Sequence):  # 在生成追加时处理块与哈希
        block_table = seq.block_table  # 当前块表
        last_block = self.blocks[block_table[-1]]  # 最后一个块
        if len(seq) % self.block_size == 1:  # 新块第一个 token
            assert last_block.hash != -1  # 上一块应已固定哈希
            block_id = self.free_block_ids[0]  # 取空闲块
            self._allocate_block(block_id)  # 分配块
            block_table.append(block_id)  # 追加到块表
        elif len(seq) % self.block_size == 0:  # 块刚好填满
            assert last_block.hash == -1  # 当前块应未定哈希
            token_ids = seq.block(seq.num_blocks-1)  # 获取完整块 tokens
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1  # 前缀哈希
            h = self.compute_hash(token_ids, prefix)  # 计算哈希
            last_block.update(h, token_ids)  # 写入哈希与内容
            self.hash_to_block_id[h] = last_block.block_id  # 更新映射
        else:  # 块尚未填满
            assert last_block.hash == -1  # 哈希应未设置
