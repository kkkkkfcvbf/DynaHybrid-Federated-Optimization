# 面向计算高效联邦学习的动态分层混合优化

本项目归档了论文实验所使用的源代码、完整运行命令、实验日志和绘图脚本，用于复现论文中的图表和实验结果。

评审者既可以直接使用已归档日志重新生成论文图，也可以依据 `commands/` 中保存的命令，使用相同的随机种子与超参数重新运行实验。

## 1. 项目结构

```text
钱开苹ISPA2026/
|
|-- README.md
|-- requirements.txt
|
|-- code/                          # 训练和测试源代码
|   |-- main.py                    # 所有实验的主入口
|   |-- train.py                   # 联邦训练流程
|   |-- test.py                    # 测试与评估工具
|   |-- config.py                  # 实验配置、层分组和随机种子设置
|   |-- algorithms/                # FedAvg、FedProx、FedSophia及DynaHybrid实现
|   |-- models/                    # AlexNet、ResNet-18和GoogLeNet
|   `-- utils/                     # 日志、层评分和FLOPs统计工具
|
|-- commands/                      # 论文各图表对应的完整运行命令
|   |-- figure2_commands.md
|   |-- figure3_commands.md
|   |-- table1_commands.md
|   |-- table2_commands.md
|   |-- table3_commands.md
|   `-- table4_commands.md
|
|-- datasets/                      # 实验数据集目录
|
|-- logs/                          # 论文实验的终端日志
|   |-- figure2.logs/
|   |-- figure3.logs/
|   |-- table1.logs/
|   |-- table2.logs/
|   |-- table3.logs/
|   `-- table4.logs/
|
|-- figures/
|   |-- figure1.pdf
|   |-- figure2.pdf
|   |-- figure3.pdf
|   `-- figure_generation_scripts/
|       |-- plot_fig1.py
|       |-- plot_fig2.py
|       `-- plot_fig3.py
|
`-- paper/                         # 论文PDF
```

## 2. 实验环境

归档实验在 Linux GPU 服务器上运行，主要环境如下：

```text
GPU：NVIDIA GeForce RTX 4090，24 GB显存
CUDA：12.2（以nvidia-smi显示为准）
Python：3.10系列
```

主要 Python 依赖记录在 `requirements.txt` 中：

```text
torch==2.5.1
torchvision==0.20.1
numpy==1.26.4
pandas==2.2.3
matplotlib==3.9.2
```

复现实验前可使用以下命令记录本地环境：

```bash
python --version
python -c "import torch, torchvision, numpy, pandas, matplotlib; print('torch', torch.__version__); print('torchvision', torchvision.__version__); print('numpy', numpy.__version__); print('pandas', pandas.__version__); print('matplotlib', matplotlib.__version__); print('cuda available', torch.cuda.is_available()); print('cuda version', torch.version.cuda)"
nvidia-smi
```

## 3. 安装方法

解压项目并进入根目录：

```bash
unzip 钱开苹ISPA2026.zip
cd 钱开苹ISPA2026
```

使用虚拟环境安装：

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

也可以使用 Conda：

```bash
conda create -n dynahybrid python=3.10 -y
conda activate dynahybrid
pip install -r requirements.txt
```

训练命令从 `code/` 目录运行，因此数据目录通常写为：

```text
--data_dir ../datasets
```

## 4. 随机种子与可复现性

论文中的多随机种子实验统一使用：

```text
42、43、44
```

代码在 `code/config.py` 中设置 Python、NumPy、PyTorch CPU 和 PyTorch CUDA 随机种子，并尽可能启用确定性 cuDNN 行为：

```python
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

不同 GPU、CUDA/cuDNN 版本和 PyTorch 构建仍可能产生轻微数值差异。因此，归档日志作为生成论文图表时所使用结果的准确记录。

## 5. 从归档日志快速生成论文图

在项目根目录运行：

```bash
python figures/figure_generation_scripts/plot_fig2.py
python figures/figure_generation_scripts/plot_fig3.py
```

脚本分别读取：

```text
logs/figure2.logs/
logs/figure3.logs/
```

并生成：

```text
figures/figure2.pdf
figures/figure3.pdf
```

## 6. 从源代码完整复现实验

所有完整实验命令均保存在 `commands/` 中。运行训练前先进入代码目录：

```bash
cd code
```

例如，选择物理 GPU 0：

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

设置 `CUDA_VISIBLE_DEVICES` 后，程序内部仍使用：

```text
--device cuda:0
```

### 6.1 Figure 2、Table I和Table II：IID主实验

对应命令：

```text
commands/figure2_commands.md
commands/table1_commands.md
commands/table2_commands.md
```

覆盖 9 组模型—数据集组合：

```text
AlexNet  + MNIST
AlexNet  + CIFAR-10
AlexNet  + CIFAR-100
ResNet18 + MNIST
ResNet18 + CIFAR-10
ResNet18 + CIFAR-100
GoogLeNet + MNIST
GoogLeNet + CIFAR-10
GoogLeNet + CIFAR-100
```

主要算法包括：

```text
FedAvg、FedProx、FedSophia、DynaHybrid-Sophia、DynaHybrid-AdaHessian
```

每组实验均使用随机种子 42、43、44。对应日志位于：

```text
logs/figure2.logs/
logs/table1.logs/
logs/table2.logs/
```

### 6.2 Figure 3：不同二阶估计方法的可迁移性

对应命令：

```text
commands/figure3_commands.md
```

代表性任务包括：

```text
MNIST + ResNet18
CIFAR-10 + AlexNet
CIFAR-100 + AlexNet
```

比较算法包括：

```text
FedSophia、DynaHybrid-Sophia、DynaHybrid-AdaHessian
```

对应日志位于 `logs/figure3.logs/`。

### 6.3 Table III：Non-IID实验

对应命令：

```text
commands/table3_commands.md
```

主要采用 Dirichlet 标签偏斜划分，具体参数以归档命令为准。对应日志位于：

```text
logs/table3.logs/
```

### 6.4 Table IV：消融实验

对应命令：

```text
commands/table4_commands.md
```

消融实验统一采用：

```text
数据集：CIFAR-10
模型：AlexNet
数据划分：IID
随机种子：42、43、44
```
注：本次归档对 Table IV 的消融实验进行了补充和完善。

#### （1）固定层选择

固定选择主实验中较常被选中的全连接层：

```text
fc3、fc2、fc1
```

该配置用于分析固定层分配与动态选层之间的差异。

#### （2）固定与动态二阶层数

比较以下两种配置：

```text
动态评分选层 + 固定 K=3
动态评分选层 + 动态 K，K∈[2,4]
```

用于验证动态调整二阶层数量的必要性。

#### （3）Low-score Selection

新增 Low-score Selection 消融实验：

```text
选择评分最低的若干层进行二阶优化，其余层执行一阶优化。
```

该实验与默认的 High-score/Dynamic Selection 形成对照，用于验证层评分方向是否有效。如果选择低评分层后性能下降，则说明优先将二阶计算资源分配给高评分层具有合理性。

Low-score Selection 已补充 seeds 42、43、44，并将日志保存到：

```text
logs/table4.logs/low_score_selection_seed42.log
logs/table4.logs/low_score_selection_seed43.log
logs/table4.logs/low_score_selection_seed44.log
```

#### （4）DynaHybrid的Hessian估计次数

设置以下两组对照：

```text
DynaHybrid-Sophia：每次刷新估计1次
DynaHybrid-Sophia：每次刷新估计40次
```

对应日志前缀为：

```text
DH_1_estimate_seed*.log
DH_40_estimates_seed*.log
```

#### （5）全模型二阶优化的Hessian估计次数

新增全模型二阶优化对照：

```text
fedsophia_est1：全模型每次刷新只进行1次Hessian估计
fedsophia：全模型在40个本地步中进行40次Hessian估计
```

其中，原始 `fedsophia` 在 `local_steps=40` 时即对应全模型40次估计，不需要重复设置 `fedsophia_est40` 算法入口。

对应日志前缀为：

```text
FS_1_estimate_seed*.log
FS_40_estimate_seed*.log
```

该对照用于区分“减少估计次数”与“仅对部分层执行二阶更新”所带来的计算节省和性能变化。

#### （6）补充随机种子43和44

早期部分消融实验只有 seed 42。为降低单次随机实验带来的偶然性，本次归档已为这些配置补充 seed 43 和 seed 44。

因此，Table IV 中正式保留的消融配置均按以下三个随机种子运行：

```text
42、43、44
```

论文中可报告三次运行的均值和标准差；逐轮曲线可绘制三随机种子的均值，并用阴影表示标准差。

#### （7）未补充随机选层消融的原因

随机选层消融暂未纳入正式结果。初步实验中，随机选择二阶层容易造成训练不稳定，部分运行会出现损失迅速增大、非有限数值或提前终止。其主要原因是随机策略不考虑各层梯度状态和优化需求，可能将有限的二阶计算预算持续分配给当前并不适合二阶更新的层；当被选层频繁变化时，二阶状态的连续性也会受到影响，从而增加数值不稳定风险。

在这种情况下，直接汇报少量成功运行会产生选择性偏差，而将失败运行与完整运行直接求平均也不公平。因此，本项目暂不把随机选层作为正式消融结果。后续工作将从稳定化机制、状态初始化、异常检测和统一失败判定标准等方面完善随机基线，再开展系统性比较。

Table IV 的全部日志位于：

```text
logs/table4.logs/
```

## 7. 暂未补充的实验及未来工作

以下实验需要对现有算法流程、模拟环境或实验规模进行较大调整，超出了当前论文的主要研究范围，因此暂未纳入本次归档，将作为未来工作继续研究。

### 7.1 客户端部分参与

当前实验采用固定客户端参与设置。引入客户端部分参与后，需要同步修改客户端采样、梯度评分和服务器聚合机制，并进一步处理未参与客户端造成的评分缺失、评分陈旧及聚合权重变化问题。这不仅是运行参数的改变，还涉及算法流程的重新设计与验证。

### 7.2 客户端计算资源异构

计算资源异构实验需要额外构建具有不同计算速度、显存容量、通信带宽和本地训练能力的客户端模拟环境，并设计相应的资源调度和任务分配机制。现有实验环境尚未提供统一、可控的异构资源模拟，因此暂不进行该项对比。

### 7.3 成本感知动态选层

当前评分主要反映不同层的优化需求。成本感知动态选层需要重新设计评分函数，将每层计算量、Hessian估计成本、显存开销和通信代价共同纳入选层决策。这属于对现有算法机制的进一步改进，而不是简单的附加消融实验。

### 7.4 大规模数据集和模型扩展

扩展到更大规模的数据集和模型，需要重新适配网络结构和层分组方式、重新搜索学习率及其他超参数，并开展大量长时间训练。考虑到实验资源和时间成本，本次归档主要聚焦于论文中已经定义的模型和数据集组合。

### 7.5 结合自适应一阶优化与客户端漂移修正

将混合一二阶框架与 Adam、AdamW 等自适应一阶优化方法，或与 SCAFFOLD、FedDyn 等客户端漂移修正机制结合，需要引入新的优化状态、修改客户端混合更新和服务器聚合流程，并重新开展系统性对照实验。该方向具有研究价值，但超出了当前论文所关注的动态分层混合优化主题，将在未来工作中进一步研究。

## 8. 单次训练输出

每次训练会在 `--output_dir` 指定目录下生成：

```text
config.json                     # 完整实验配置
all_metrics.csv                 # 所有算法的逐轮指标
<algorithm>_metrics.csv         # 单个算法的逐轮指标
<algorithm>_compute_summary.csv # 计算量、时间和资源统计
```

当启用 `--print_every_round true` 时，终端日志会记录每轮训练损失、测试损失、测试精度、二阶层数量、层名称、Hessian时间、轮次时间和峰值显存。

## 9. 论文内容与归档文件对应关系

| 论文内容 | 运行命令 | 归档日志 | 绘图或统计文件 |
|---|---|---|---|
| Figure 1 | 无需训练 | 不适用 | `figures/figure_generation_scripts/plot_fig1.py` |
| Figure 2 | `commands/figure2_commands.md` | `logs/figure2.logs/` | `figures/figure_generation_scripts/plot_fig2.py` |
| Figure 3 | `commands/figure3_commands.md` | `logs/figure3.logs/` | `figures/figure_generation_scripts/plot_fig3.py` |
| Table I | `commands/table1_commands.md` | `logs/table1.logs/` | 从日志提取最终精度 |
| Table II | `commands/table2_commands.md` | `logs/table2.logs/` | FLOPs与时间统计 |
| Table III | `commands/table3_commands.md` | `logs/table3.logs/` | Non-IID最终精度 |
| Table IV | `commands/table4_commands.md` | `logs/table4.logs/` | 消融实验结果 |

## 10. 复现说明

1. 快速核验时，建议优先使用归档日志重新生成 Figure 2 和 Figure 3。
2. 完整训练计算成本较高；每次100轮联邦训练包含10个客户端，每轮每个客户端执行40个本地步。
3. 归档日志是生成论文图表时所使用实验结果的准确记录。
4. 使用不同 GPU、CUDA或PyTorch版本时，结果可能出现轻微数值差异，应重点比较整体趋势、均值和标准差。
5. 所有影响论文结果的主要超参数均显式写入归档命令，避免依赖隐藏默认值。
