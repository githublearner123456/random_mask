# random_mask

基于 `Conditional VAE + Transformer Seq2Seq` 的抗革兰氏阴性菌抗菌肽（AMP）条件生成项目。项目采用 `random mask` 重构训练范式，不引入负样本分类训练，核心目标是在保留 lead peptide 关键骨架的前提下，对被遮盖位点进行可控优化，并根据给定的机制描述符生成候选多肽序列。

## 项目定位

本项目面向抗革兰氏阴性菌活性 AMP 的序列优化任务。训练阶段将真实 AMP 序列随机遮盖部分位点，模型学习在机制描述符条件下恢复原始序列；生成阶段输入一条 lead peptide、指定 mask 位置，并结合目标理化性质约束，输出一组候选肽序列。整体方法兼顾了 `序列上下文学习`、`潜变量多样性建模` 与 `条件可控生成`。

## 方法概述

模型主体为条件变分自编码器与 Transformer 编码器-解码器的组合结构：

- `Transformer Encoder` 负责建模 masked peptide sequence 的全局上下文依赖
- `Conditional VAE` 负责学习潜在分布，使模型具备多样化候选生成能力
- `Descriptor Conditioning` 将机制描述符映射为条件向量，与序列表示共同参与编码和解码
- `Transformer Decoder` 在潜变量与条件约束下恢复原始序列，并生成局部优化候选

本项目当前固定采用：

- `random mask only`
- `conditional VAE-seq2seq`
- `no negative-sample training`

## 训练目标

训练时，对真实 AMP 序列按随机比例进行遮盖，模型学习恢复 original sequence。主要评估内容包括：

- `masked token accuracy`
- `token accuracy`
- `full sequence recovery rate`
- `edit distance`
- `normalized edit similarity`

项目中已经加入以下训练机制以提升稳定性与可复现性：

- 验证集监控
- Early Stopping
- Learning Rate Scheduler
- Gradient Clipping
- AdamW 与 Weight Decay
- KL Annealing
- AMP 混合精度训练
- 自动训练曲线绘图

## 支持的生成条件

当前 `generate.py` 支持以下英文条件输入：

- `--lead-sequence`
- `--mask-positions`
- `--net-charge`
- `--hydrophobicity`
- `--amphiphilicity-index`
- `--helix-propensity`
- `--num-samples`

其中，`lead-sequence + mask-positions + num-samples` 为必填项，其余条件为可选项。

## 项目结构

```text
random_mask/
├─ configs/               # 配置文件
├─ dataset/               # 训练/验证/测试集
├─ scripts/               # 训练、生成、mask ratio 对比等脚本
├─ src/amp_gen/           # 核心模型、描述符、数据处理与推理逻辑
└─ outputs/               # 本地实验输出（默认不上传权重）
```

## 环境准备

建议使用 Python 3.9 及以上，并提前安装以下核心依赖：

- `torch`
- `pandas`
- `pyyaml`
- `matplotlib`
- `numpy`

如果使用 Conda，可先进入自己的 PyTorch 环境后再运行脚本。

## 使用方法

### 1. 训练模型

```bash
python scripts/train.py
```

如需指定配置文件：

```bash
python scripts/train.py --config configs/default.yaml
```

训练结束后会自动输出训练日志与训练曲线。

### 2. 生成候选肽

```bash
python scripts/generate.py \
  --lead-sequence SYWVRASGGGFFFLSRIFRRR \
  --mask-positions 6,7,8,9 \
  --net-charge 6 \
  --hydrophobicity 0.2 \
  --amphiphilicity-index 0.30 \
  --helix-propensity 1.00 \
  --num-samples 20
```

生成结果将保存为 `generated_candidates.csv`，并自动附带候选序列的基础性质统计。

### 3. 比较不同 mask ratio

```bash
python scripts/run_mask_ratio_study.py
```

该脚本可自动对多组 `random mask ratio` 进行训练与比较，并输出性能图与最优组结论。

## 当前实验结论

在保持模型结构、数据划分和训练策略一致的前提下，对 `0.10-0.25`、`0.25-0.40`、`0.40-0.55` 三组 `random mask ratio` 进行了比较。结果表明：

- 较高 mask ratio 在局部 `masked token accuracy` 上可能更高
- 但整体 `token accuracy`、`edit distance` 与 `normalized edit similarity` 未必更优
- 综合重构能力与后续小规模生成复筛选结果，`0.10-0.25` 是当前项目中更平衡的设置

这说明对当前数据规模与任务设定而言，中低强度随机遮盖更有利于稳定学习 AMP 的序列上下文与条件优化规律。

## 注意事项

- 本仓库默认不上传模型权重与大体积中间输出
- 训练与生成阶段均要求输入序列仅包含标准 20 种氨基酸
- 若使用在线预测器（如 AMP Scanner），建议进一步过滤长度与 FASTA 编码格式

## 适用场景

本项目适用于：

- 抗革兰氏阴性菌 AMP 的 lead peptide 局部优化
- 条件约束下的候选肽生成
- 基于 random mask 的序列重构与可控生成实验
- 课程设计、毕业设计或小规模科研原型验证

## 致谢

本项目围绕抗菌肽生成与机制约束优化任务构建，适合作为 `conditional VAE-seq2seq + Transformer` 在生物序列设计中的一个可复现实验框架。
