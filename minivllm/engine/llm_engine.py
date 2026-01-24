import atexit  # 注册程序退出时的清理回调
from dataclasses import fields  # 读取 dataclass 字段信息
from time import perf_counter  # 高精度计时
from tqdm.auto import tqdm  # 进度条展示
from transformers import AutoTokenizer  # 自动加载分词器
import torch.multiprocessing as mp  # 多进程支持

from minivllm.config import Config  # 配置定义
from minivllm.sampling_params import SamplingParams  # 采样参数
from minivllm.engine.sequence import Sequence  # 序列对象
from minivllm.engine.scheduler import Scheduler  # 调度器
from minivllm.engine.model_runner import ModelRunner  # 模型执行器


class LLMEngine:  # 推理引擎入口

    def __init__(self, model, **kwargs):  # 初始化引擎
        config_fields = {field.name for field in fields(Config)}  # 获取 Config 字段名集合
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}  # 过滤kwargs中的配置参数，只保留Config中的字段
        config = Config(model, **config_kwargs)  # 构造配置
        self.ps = []  # 存放并行进程
        self.events = []  # 存放进程事件
        # windows环境下，使用spawn模式，为了创建TP的子进程
        ctx = mp.get_context("spawn")
        # TP的多进程管理
        for i in range(1, config.tensor_parallel_size):  
            event = ctx.Event()  # 进程间事件，用于主进程和子进程的同步
            process = ctx.Process(target=ModelRunner, args=(config, i, event))  # 创建子进程
            process.start()  # 启动子进程
            self.ps.append(process)  # 记录进程
            self.events.append(event)  # 记录事件
        self.model_runner = ModelRunner(config, 0, self.events)  # 主进程的模型执行器
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)  # 加载分词器
        config.eos = self.tokenizer.eos_token_id  # 设置 EOS id
        self.scheduler = Scheduler(config)  # 创建调度器
        atexit.register(self.exit)  # 注册退出清理

    def exit(self):  # 退出时清理资源
        self.model_runner.call("exit")  # 通知模型执行器退出
        del self.model_runner  # 释放主执行器
        for p in self.ps:  # 等待子进程结束
            p.join()  # 阻塞等待

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):  # 添加生成请求
        if isinstance(prompt, str):  # 若为字符串
            prompt = self.tokenizer.encode(prompt)  # 先分词编码
        seq = Sequence(prompt, sampling_params)  # 构造序列
        self.scheduler.add(seq)  # 交给调度器

    def step(self):  # 执行一次调度与推理
        seqs, is_prefill = self.scheduler.schedule()  # 取得调度批次与是否预填
        token_ids = self.model_runner.call("run", seqs, is_prefill)  # 运行模型得到 token
        self.scheduler.postprocess(seqs, token_ids)  # 后处理更新状态
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]  # 收集完成序列
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)  # 统计吞吐：预填用 token 数，解码用序列数取负
        return outputs, num_tokens  # 返回输出与吞吐计数

    def is_finished(self):  # 是否所有请求完成
        return self.scheduler.is_finished()  # 委托给调度器

    def generate(  # 批量生成接口
        self,
        prompts: list[str] | list[list[int]],  # 输入提示列表
        sampling_params: SamplingParams | list[SamplingParams],  # 采样参数或其列表
        use_tqdm: bool = True,  # 是否显示进度条
    ) -> list[str]:  # 返回解码后的字符串列表
        if use_tqdm:  # 需要进度条时
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)  # 创建进度条
        if not isinstance(sampling_params, list):  # 若参数非列表
            sampling_params = [sampling_params] * len(prompts)  # 复制成与 prompt 等长
        for prompt, sp in zip(prompts, sampling_params):  # 逐条请求入队
            self.add_request(prompt, sp)  # 添加请求
        outputs = {}  # 存放序列结果
        prefill_throughput = decode_throughput = 0.  # 预填与解码吞吐统计
        while not self.is_finished():  # 循环直到全部完成
            t = perf_counter()  # 记录开始时间
            output, num_tokens = self.step()  # 运行一步
            if use_tqdm:  # 更新进度条指标
                if num_tokens > 0:  # 预填阶段，num_tokens 为正
                    prefill_throughput = num_tokens / (perf_counter() - t)  # 计算预填吞吐
                else:  # 解码阶段，num_tokens 为负的序列数
                    decode_throughput = -num_tokens / (perf_counter() - t)  # 计算解码吞吐
                pbar.set_postfix({  # 更新进度条附加信息
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            for seq_id, token_ids in output:  # 处理已完成序列输出
                outputs[seq_id] = token_ids  # 记录结果
                if use_tqdm:  # 更新进度条进度
                    pbar.update(1)  # 完成一条请求
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]  # 按 seq_id 排序
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]  # 解码文本并附带 token
        if use_tqdm:  # 关闭进度条
            pbar.close()
        return outputs  # 返回结果
