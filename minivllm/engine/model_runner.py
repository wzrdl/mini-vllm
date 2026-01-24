import pickle  # 序列化/反序列化
import torch  # 张量库
import torch.distributed as dist  # 分布式通信
from multiprocessing.synchronize import Event  # 进程事件
from multiprocessing.shared_memory import SharedMemory  # 共享内存

from minivllm.config import Config  # 配置
from minivllm.engine.sequence import Sequence  # 序列
from minivllm.models.models import model_dict  # 模型
from minivllm.layers.sampler import Sampler  # 采样器
from minivllm.utils.context import set_context, get_context, reset_context  # 上下文管理
from minivllm.utils.loader import load_model  # 权重加载


class ModelRunner:  # 模型执行器

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):  # 初始化
        self.config = config  # 保存配置
        hf_config = config.hf_config  # HF 配置
        self.block_size = config.kvcache_block_size  # KV 块大小
        self.enforce_eager = config.enforce_eager  # 是否强制 eager
        self.world_size = config.tensor_parallel_size  # 并行大小
        self.rank = rank  # 当前 rank
        self.event = event  # 事件或事件列表

        '''
        nccl:NVIDIA 的 GPU 通信库（Collective Communications），专门做多 GPU 间的高效数据同步（如 all-reduce、broadcast）。
        在 PyTorch 分布式里，nccl 是 GPU 场景的首选后端。
        tcp://localhost:2333:进程组初始化用的 TCP 地址，告诉各个进程去哪里“碰头”建立通信。localhost:2333 表示单机本地端口 2333。
        '''
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)  # 初始化进程组
        torch.cuda.set_device(rank)  # 绑定设备
        default_dtype = torch.get_default_dtype()  # 记录默认 dtype
        torch.set_default_dtype(hf_config.torch_dtype)  # 设置默认 dtype
        torch.set_default_device("cuda")  # 默认设备改为 GPU
        self.model = model_dict[hf_config.model_type](hf_config)  # 构建模型
        load_model(self.model, config.model)  # 加载权重
        self.sampler = Sampler()  # 创建采样器
        self.warmup_model()  # 预热模型
        self.allocate_kv_cache()  # 分配 KV 缓存
        if not self.enforce_eager:  # 若允许图捕获
            self.capture_cudagraph()  # 捕获 CUDA 图
        torch.set_default_device("cpu")  # 恢复默认设备
        torch.set_default_dtype(default_dtype)  # 恢复默认 dtype

        if self.world_size > 1:  # 多进程场景
            if rank == 0:  # 主进程
                self.shm = SharedMemory(name="minivllm", create=True, size=2**20)  # 创建共享内存
                dist.barrier()  # 同步
            else:  # 工作进程
                dist.barrier()  # 等待主进程
                self.shm = SharedMemory(name="minivllm")  # 连接共享内存
                self.loop()  # 进入事件循环

    def exit(self):  # 退出清理
        if self.world_size > 1:  # 多进程需释放共享内存
            self.shm.close()  # 关闭句柄
            dist.barrier()  # 同步
            if self.rank == 0:  # 主进程删除
                self.shm.unlink()  # 删除共享内存
        if not self.enforce_eager:  # 若捕获过图
            del self.graphs, self.graph_pool  # 释放图与池
        torch.cuda.synchronize()  # 同步 GPU
        dist.destroy_process_group()  # 销毁进程组

    def loop(self):  # 工作进程循环
        while True:  # 持续监听
            method_name, args = self.read_shm()  # 从共享内存读取请求
            self.call(method_name, *args)  # 执行方法
            if method_name == "exit":  # 收到退出
                break  # 跳出循环

    def read_shm(self):  # 工作进程读取共享内存
        assert self.world_size > 1 and self.rank > 0  # 仅工作进程调用
        self.event.wait()  # 等待事件
        n = int.from_bytes(self.shm.buf[0:4], "little")  # 读取长度
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])  # 反序列化方法与参数
        self.event.clear()  # 清理事件
        return method_name, args  # 返回

    def write_shm(self, method_name, *args):  # 主进程写入共享内存
        assert self.world_size > 1 and self.rank == 0  # 仅主进程
        data = pickle.dumps([method_name, *args])  # 序列化请求
        n = len(data)  # 数据长度
        self.shm.buf[0:4] = n.to_bytes(4, "little")  # 写入长度
        self.shm.buf[4:n+4] = data  # 写入数据
        for event in self.event:  # 通知各子进程
            event.set()  # 触发事件

    def call(self, method_name, *args):  # 调用方法（主/子皆可）
        if self.world_size > 1 and self.rank == 0:  # 主进程需广播给子进程
            self.write_shm(method_name, *args)  # 写共享内存
        method = getattr(self, method_name, None)  # 获取方法
        return method(*args)  # 调用并返回

    def warmup_model(self):  # 模型预热
        torch.cuda.empty_cache()  # 清空缓存
        torch.cuda.reset_peak_memory_stats()  # 重置峰值
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len  # 读取限制
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)  # 计算预热序列数
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]  # 构造全零序列
        self.run(seqs, True)  # 运行预填
        torch.cuda.empty_cache()  # 再清空缓存

    def allocate_kv_cache(self):  # 分配 KV 缓存
        config = self.config  # 配置引用
        hf_config = config.hf_config  # HF 配置
        free, total = torch.cuda.mem_get_info()  # 获取显存信息
        used = total - free  # 已用显存
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]  # 峰值占用
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]  # 当前占用
        num_kv_heads = hf_config.num_key_value_heads // self.world_size  # 本 rank KV 头数
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)  # 头维
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize  # 每块字节
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes  # 可分配块数
        assert config.num_kvcache_blocks > 0  # 至少一块
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)  # 分配 KV 缓存
        layer_id = 0  # 层计数
        for module in self.model.modules():  # 遍历模块
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):  # 需要绑定缓存
                module.k_cache = self.kv_cache[0, layer_id]  # 绑定 k 缓存
                module.v_cache = self.kv_cache[1, layer_id]  # 绑定 v 缓存
                layer_id += 1  # 层递增

    def prepare_block_tables(self, seqs: list[Sequence]):  # 生成 block table 张量
        max_len = max(len(seq.block_table) for seq in seqs)  # 找到最长块表
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]  # 填充对齐
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # 拷贝到 GPU
        return block_tables  # 返回

    # 推理的第一个阶段，准备prefill的 logical KV Blocks到 Physical KV Blocks的映射
    def prepare_prefill(self, seqs: list[Sequence]):  # 准备预填输入
        input_ids = []  # 输入 token
        positions = []  # 位置
        cu_seqlens_q = [0]  # query 前缀和
        cu_seqlens_k = [0]  # key 前缀和
        max_seqlen_q = 0  # 最大 q 长
        max_seqlen_k = 0  # 最大 k 长
        slot_mapping = []  # 槽位映射
        block_tables = None  # 可能的块表
        for seq in seqs:  # 遍历序列
            # 所有序列的新 token 拼到一起形成一个大 input_ids 和 positions。
            seqlen = len(seq)  # 当前长度
            input_ids.extend(seq[seq.num_cached_tokens:])  # 将所有序列的token拼接起来，组成input_ids
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))  # 对应位置
            seqlen_q = seqlen - seq.num_cached_tokens  # 新增 Q 长度
            seqlen_k = seqlen  # K 长度
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)  # 更新前缀和
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)  # 更新前缀和
            max_seqlen_q = max(seqlen_q, max_seqlen_q)  # 更新最大 Q
            max_seqlen_k = max(seqlen_k, max_seqlen_k)  # 更新最大 K
            if not seq.block_table:    # warmup 期间无块
                continue  # 跳过槽位映射
            for i in range(seq.num_cached_blocks, seq.num_blocks):  # 从未缓存块开始
                start = seq.block_table[i] * self.block_size  # 块起始
                if i != seq.num_blocks - 1:  # 非最后块
                    end = start + self.block_size  # 完整块结束
                else:  # 最后块
                    end = start + seq.last_block_num_tokens  # 部分块结束
                slot_mapping.extend(list(range(start, end)))  # 填写槽位
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache 存在
            block_tables = self.prepare_block_tables(seqs)  # 准备块表
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)  # 输入 ID 张量
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)  # 位置张量
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # Q 前缀和
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # K 前缀和
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # 槽位映射
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)  # 设置上下文
        return input_ids, positions  # 返回输入与位置

    def prepare_decode(self, seqs: list[Sequence]):  # 准备解码输入
        input_ids = []  # 输入 token
        positions = []  # 位置
        slot_mapping = []  # 槽位映射
        context_lens = []  # 上下文长度
        for seq in seqs:  # 遍历序列
            input_ids.append(seq.last_token)  # 取最后一个 token
            positions.append(len(seq) - 1)  # 其位置
            context_lens.append(len(seq))  # 上下文长度
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)  # 槽位映射
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)  # 输入张量
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)  # 位置张量
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # 槽位张量
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)  # 上下文长度张量
        block_tables = self.prepare_block_tables(seqs)  # 块表
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)  # 设置上下文
        return input_ids, positions  # 返回输入与位置

    def prepare_sample(self, seqs: list[Sequence]):  # 准备温度
        temperatures = []  # 温度列表
        for seq in seqs:  # 遍历
            temperatures.append(seq.temperature)  # 取温度
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)  # 转张量
        return temperatures  # 返回

    @torch.inference_mode()  # 推理模式
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):  # 执行模型
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:  # 预填或强制 eager 或 batch 大
            return self.model.compute_logits(self.model(input_ids, positions))  # 直接前向
        else:  # 使用 CUDA 图
            bs = input_ids.size(0)  # batch size
            context = get_context()  # 获取上下文
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]  # 选择合适图
            graph_vars = self.graph_vars  # 共享变量
            graph_vars["input_ids"][:bs] = input_ids  # 填充输入
            graph_vars["positions"][:bs] = positions  # 填充位置
            graph_vars["slot_mapping"].fill_(-1)  # 重置映射
            graph_vars["slot_mapping"][:bs] = context.slot_mapping  # 填充映射
            graph_vars["context_lens"].zero_()  # 清零长度
            graph_vars["context_lens"][:bs] = context.context_lens  # 填充长度
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables  # 填充块表
            graph.replay()  # 重放图
            return self.model.compute_logits(graph_vars["outputs"][:bs])  # 计算 logits

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:  # 运行一次推理
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)  # 准备输入
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None  # 仅 rank0 需要温度
        logits = self.run_model(input_ids, positions, is_prefill)  # 模型前向
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None  # 仅 rank0 采样
        reset_context()  # 重置上下文
        return token_ids  # 返回 token

    @torch.inference_mode()  # 推理模式
    def capture_cudagraph(self):  # 捕获 CUDA 图
        config = self.config  # 配置引用
        hf_config = config.hf_config  # HF 配置
        max_bs = min(self.config.max_num_seqs, 512)  # 最大批大小
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size  # 最大块数
        input_ids = torch.zeros(max_bs, dtype=torch.int64)  # 输入占位
        positions = torch.zeros(max_bs, dtype=torch.int64)  # 位置占位
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)  # 槽位占位
        context_lens = torch.zeros(max_bs, dtype=torch.int32)  # 长度占位
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)  # 块表占位
        outputs = torch.zeros(max_bs, hf_config.hidden_size)  # 输出占位
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))  # 支持的 batch 大小列表
        self.graphs = {}  # 存放图
        self.graph_pool = None  # 图内存池

        for bs in reversed(self.graph_bs):  # 从大到小捕获
            graph = torch.cuda.CUDAGraph()  # 创建图
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])  # 设置上下文
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup 运行
            with torch.cuda.graph(graph, self.graph_pool):  # 捕获范围
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # 捕获模型
            if self.graph_pool is None:  # 初始化池
                self.graph_pool = graph.pool()  # 保存池
            self.graphs[bs] = graph  # 保存图
            torch.cuda.synchronize()  # 同步
            reset_context()  # 重置上下文

        self.graph_vars = dict(  # 保存共享变量
            input_ids=input_ids,  # 输入占位
            positions=positions,  # 位置占位
            slot_mapping=slot_mapping,  # 槽位占位
            context_lens=context_lens,  # 长度占位
            block_tables=block_tables,  # 块表占位
            outputs=outputs,  # 输出占位
        )
