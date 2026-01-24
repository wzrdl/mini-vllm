import os  # 文件路径操作
from glob import glob  # 通配符文件遍历
import torch  # 张量库
from torch import nn  # 神经网络模块
from safetensors import safe_open  # 安全加载 safetensors


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):  # 默认权重加载器
    param.data.copy_(loaded_weight)  # 直接复制权重


def load_model(model: nn.Module, path: str):  # 加载模型权重
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})  # 读取打包映射
    for file in glob(os.path.join(path, "*.safetensors")):  # 遍历 safetensors 文件
        with safe_open(file, "pt", "cpu") as f:  # CPU 上打开权重文件
            for weight_name in f.keys():  # 遍历权重键
                for k in packed_modules_mapping:  # 检查是否为打包权重
                    if k in weight_name:  # 命中打包前缀
                        v, shard_id = packed_modules_mapping[k]  # 映射到真实参数名与分片 id
                        param_name = weight_name.replace(k, v)  # 替换得到参数名
                        param = model.get_parameter(param_name)  # 获取参数
                        weight_loader = getattr(param, "weight_loader")  # 获取参数自定义加载器
                        weight_loader(param, f.get_tensor(weight_name), shard_id)  # 按分片加载
                        break  # 已处理当前权重
                else:  # 非打包权重
                    param = model.get_parameter(weight_name)  # 获取参数
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)  # 获取加载器或默认
                    weight_loader(param, f.get_tensor(weight_name))  # 加载权重
