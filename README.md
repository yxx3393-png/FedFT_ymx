# FedFT_GC

FedFT_GC 是一个基于 [FedLab](https://github.com/SMILELab-FL/FedLab) 二次开发的联邦学习实验项目。项目保留了 FedLab 原有的核心通信、客户端/服务端管理、数据划分和算法组件，并在此基础上加入了面向个性化联邦学习的 LoRA 微调、特征增强数据集和全局/本地双模型更新流程。

## 主要内容

- 基于 FedLab 的联邦学习训练流程。
- 支持服务端聚合 LoRA 参数，并将聚合后的 LoRA 增量临时融合到全局模型中评估。
- 主实验文件为 `LoRA_data.py`，其中同时包含全局模型更新和本地个性化模型更新。
- 支持使用特征提取器构造增强数据集。
- 提供 CIFAR10 + GoogleNet + LoRA 的联邦训练实验入口。
- 输出训练过程中的全局准确率、全局损失、本地准确率和本地损失曲线。

## 项目结构

```text
.
├── LoRA_data.py                         # 联邦微调入口
├── requirements.txt                     # Python 依赖
├── fedlab/                              # 基于 FedLab 修改后的框架代码
│   ├── contrib/algorithm/
│   │   ├── basic_client.py            # LoRA 客户端训练器等扩展
│   │   └── basic_server.py
|   |   ```             # LoRA 服务端聚合逻辑
│   ├── core/                            # FedLab 原有核心通信与管理模块
│   ├── models/                          # LeNet、MLP、GoogleNet等模型
│   └── utils/                           # 聚合、评估、序列化等工具
├── examples/                            # FedLab 示例代码
├── tests/                               # FedLab 测试代码
├── tutorials/                           # FedLab 教程材料
└── visualizations/                      # 可视化结果示例
```

## 与 FedLab 的关系

本项目直接复用了 FedLab 的目录结构和大量基础组件，包括：

- `fedlab.core`：客户端、服务端、通信与 standalone 流程。
- `fedlab.utils`：模型参数序列化、聚合、评估工具等。
- `fedlab.contrib.dataset`：联邦数据划分和数据集封装。
- `fedlab.contrib.algorithm`：FedAvg、FedProx、SCAFFOLD、FedNova、FedDyn 等算法基础代码。

在此基础上，本项目主要扩展了：

- `LoRASerialClientTrainer`：客户端侧 LoRA 参数训练与上传。
- `SyncServerHandler_LoRA`：服务端侧 LoRA 参数聚合与下发。
- `SharedLoRAModule`：对线性层和卷积层注入 LoRA 适配分支。
- `PathologicalCIFAR10_v1`：CIFAR10 的非 IID 划分与个性化数据扩展。
- `CIFARFeatureExtractor`：用于构造增强样本并同步教师模型特征。

## 环境安装

建议使用 Conda 或 virtualenv 创建独立环境。

```bash
pip install -r requirements.txt
```

如果需要 GPU 训练，请根据本机 CUDA 版本安装匹配的 PyTorch 和 torchvision。`requirements.txt` 中只给出了基础版本范围。

## 数据与预训练模型

运行实验前需要准备数据集和预训练权重。

### 实验配置

`LoRA_data.py` 会使用 CIFAR10，并依赖CINIC下预训练的GoogleNet权重。

当前默认 GPU 设备为：

```python
torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
```

如果只有一张显卡或显卡编号不同，请修改为 `cuda:0` 或其他可用设备。

## 运行实验

### 运行主实验

```bash
python LoRA_data.py
```

该脚本默认配置：
- LoRA rank 范围：6 到 12
- LoRA 策略：`factorized`
- CIFAR10 划分方式：Dirichlet，`alpha=10.0`

训练结束后会生成：

```text
global_acc2.png
global_loss2.png
local_acc2.png
local_loss2.png
acc_loss_v2.xlsx
```

## 关键实验流程

`LoRA_data.py` 是项目主文件，整体流程如下：

1. 构建实验参数。
2. 初始化随机种子和训练设备。
3. 加载 GoogleNet 全局模型和 LeNet 本地模型。
4. 加载预训练 GoogleNet 权重，并重置分类头。
5. 初始化 `CIFARFeatureExtractor`。
6. 初始化 `SyncServerHandler_LoRA` 和 `LoRASerialClientTrainer`。
7. 构建客户端数据。
8. 每轮服务端采样客户端，下发上一轮聚合后的 LoRA 参数。
9. 客户端执行两部分更新：全局模型侧的 LoRA 参数更新，以及本地个性化模型更新。
10. 客户端上传更新后的 LoRA 参数。
11. 服务端聚合客户端上传的 LoRA 参数。
12. 将聚合后的 LoRA 增量融合到全局模型中进行评估。
13. 对各客户端本地模型进行个性化性能评估。
14. 记录并保存全局和本地性能指标。

## 注意事项

- 该仓库中 `fedlab/` 不是原始 FedLab 的纯净版本，已经包含本项目实验所需修改。
- `LoRA_data.py` 是当前主实验入口，运行前必须检查预训练权重路径和 GPU 编号。
- 训练脚本会自动下载数据集，第一次运行需要网络或已提前准备好数据。


## 致谢

本项目基于 FedLab 框架修改和扩展。FedLab 是一个灵活的联邦学习研究框架，提供了联邦学习仿真的核心模块、数据划分工具、通信流程和常见算法实现。

FedLab 原项目地址：

```text
https://github.com/SMILELab-FL/FedLab
```

如使用本项目中的代码或实验结果，请注明本项目是在 FedLab 基础上进行二次开发。
