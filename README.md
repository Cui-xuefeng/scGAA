# scGAA

**single-cell Gene Attention Annotation** —— 基于基因集注意力机制的 Transformer 单细胞转录组细胞类型自动注释工具。

scGAA 将单细胞基因表达数据通过掩码线性层映射为「基因集（gene set）」嵌入，再利用多头自注意力（含水平 / 垂直双向注意力）提取特征，并以 CLS token 完成细胞类型分类，可用于对查询数据集进行快速、准确的细胞类型注释。

## 项目简介

### 背景

单细胞 RNA 测序（scRNA-seq）技术能够在单细胞分辨率下测量基因表达，是解析组织异质性、发育轨迹与疾病机制的核心手段。然而，对测序产生的细胞进行准确的**细胞类型注释**一直是一项耗时且依赖专家经验的工作。传统方法多依赖 marker 基因或无监督聚类后的人工比对，存在主观性强、跨数据集一致性差等不足。

scGAA 借鉴 Vision Transformer（ViT）的思想，将「基因 → 基因集 → 细胞类型」的生物学层级关系显式编码进网络结构，通过注意力机制自动学习基因集之间的协同关系，从而实现端到端的细胞类型自动注释。

### 核心特性

- **基因集稀疏嵌入**：通过二值掩码矩阵将每个基因仅连接到所属基因集，保留生物学可解释性，同时降低参数量。
- **双向注意力机制**：在标准水平注意力之外引入垂直方向注意力，全方位捕捉基因集间关联。
- **复门控注意力（Complex Gated Attention）**：对 q、k、v 引入门控单元，增强注意力的选择性建模能力。
- **未知类型拒识**：基于置信度阈值 `cutoff` 自动识别训练时未见过的细胞类型，标记为 `Unknown`，避免错误注释。
- **端到端流程**：内置数据预处理、模型训练、推理预测与可视化评估的完整链路。

### 应用场景

- 对新的 scRNA-seq 查询数据集进行细胞类型自动注释
- 跨批次 / 跨平台数据的细胞类型迁移注释
- 单细胞图谱构建中的大规模批量标注
- 注释结果的可视化展示与质量评估（UMAP、混淆矩阵）

### 工作流程

```
原始数据 → 预处理(QC/归一化/高变基因筛选) → 基因集掩码映射 → 双向多头自注意力 → CLS token 分类 → 细胞类型注释 → 可视化评估
```

## 结果展示

以下为 `main.py` 在测试数据集上的运行结果，所有图片保存于 [scGAA_plots/](scGAA_plots/) 目录。

### 1. 细胞类型 UMAP 对比（test_adata）

左侧为真实细胞类型标注，右侧为 scGAA 预测结果。可见预测分布与真实标签高度吻合，簇边界清晰。

<p align="center">
  <img src="scGAA_plots/test_adata_celltype_umap.png" width="45%" alt="真实细胞类型 UMAP" />
  <img src="scGAA_plots/test_adata_prediction_umap.png" width="45%" alt="scGAA 预测 UMAP" />
</p>

### 2. 混淆矩阵热图（test_adata）

归一化混淆矩阵展示各细胞类型的识别准确率，对角线越接近 1 表示预测越准确。

<p align="center">
  <img src="scGAA_plots/test_adata_confusion_matrix.png" width="70%" alt="test_adata 混淆矩阵" />
</p>

### 3. UMAP 对比图（test.h5ad）

在第二个独立测试集上，真实标签与预测标签的 UMAP 并排对比。

<p align="center">
  <img src="scGAA_plots/test_h5ad_umap_comparison.png" width="80%" alt="test.h5ad UMAP 对比" />
</p>

### 4. 混淆矩阵热图（test.h5ad）

<p align="center">
  <img src="scGAA_plots/test_h5ad_confusion_matrix.png" width="70%" alt="test.h5ad 混淆矩阵" />
</p>

## 目录结构

```
scGAA/
├── scGAA/                      # 核心算法包
│   ├── __init__.py             # 对外接口：train / pre
│   ├── scGAA_model.py          # Transformer 模型定义（注意力、Block、特征嵌入）
│   ├── train.py                # 训练流程：数据划分、平衡、训练与验证
│   ├── pre.py                  # 推理流程：加载权重并预测细胞类型
│   ├── preprocess.py           # 数据预处理（QC、归一化、高变基因筛选）
│   └── customized_linear.py    # 带掩码的自定义线性层（基因→基因集映射）
├── data/                       # 训练 / 测试数据（.h5ad）
├── None/                       # 训练产物（project=None 时生成）
│   ├── model-0 ~ model-6.pth   # 各 epoch 模型权重
│   ├── mask.npy                # 基因集掩码矩阵
│   ├── node.csv                # 基因集节点列表
│   └── label_dictionary.csv    # 标签编码字典
├── runs/                       # TensorBoard 训练日志
├── scGAA_plots/                # 推理与可视化输出图片
├── main.py                     # 使用示例（训练 + 预测 + 可视化）
└── requirements.txt            # 依赖清单
```

## 环境依赖

详见 [requirements.txt](requirements.txt)，核心依赖：

- Python 3.8+
- torch==2.1.0
- scanpy==1.10.2 / anndata==0.10.8
- scikit_learn==1.1.3
- numpy==1.23.5 / pandas==2.0.3 / scipy==1.14.0
- einops==0.8.0 / tqdm==4.66.1
- omicverse（可视化用，可选）

安装方式：

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 数据预处理

对原始单细胞数据进行质控、归一化与高变基因筛选，输出 `preprocessed_data.h5ad`：

```bash
cd scGAA
python preprocess.py
```

### 2. 训练模型

在 `main.py` 中调用 `scGAA.train`，传入 AnnData 对象与标签列名：

```python
import scGAA
import scanpy as sc

train_adata = sc.read('data/train_adata.h5ad')
scGAA.train(
    train_adata,
    project='None',          # 训练产物保存目录
    label_name='celltype',   # obs 中的标签列
    max_g=399,
    max_gs=399,
    mask_ratio=0.015,        # 基因集掩码稀疏度
    n_unannotated=1,
    batch_size=64,
    embed_dim=48,
    depth=2,
    num_heads=4,
    lr=0.001,
    epochs=10,
    lrf=0.01
)
```

训练完成后，权重 `model-{epoch}.pth`、掩码 `mask.npy` 与标签字典 `label_dictionary.csv` 会保存到 `project` 目录下。

### 3. 预测注释

若直接使用已训练好的权重进行预测，可从下方夸克网盘下载所需文件，并将其放入项目的 `None/` 目录下：

**模型权重 `model-3.pth`：**

- **夸克网盘链接**：https://pan.quark.cn/s/2020c41053f5?pwd=MBKq
- **提取码**：MBKq

**掩码矩阵 `mask.npy`：**

- **夸克网盘链接**：https://pan.quark.cn/s/fd74e384f36c?pwd=J8TD
- **提取码**：J8TD

加载预训练权重对查询数据进行注释：

```python
import scGAA
import scanpy as sc

test_adata = sc.read('data/test_adata.h5ad')
new_adata = scGAA.pre(
    test_adata,
    model_weight_path='None/model-3.pth',
    project='None'
)
# new_adata.obs['Prediction']  预测的细胞类型
# new_adata.obs['Probability'] 预测置信度
```

### 4. 评估与可视化

`main.py` 完整演示了从预测到评估（Accuracy / Macro-F1）再到可视化的流程，会自动生成 UMAP 对比图与归一化混淆矩阵热图。运行：

```bash
python main.py
```

结果图片保存至 [scGAA_plots/](scGAA_plots/) 目录，效果见上方[结果展示](#结果展示)章节。

## 模型原理

scGAA 的核心是一种面向单细胞数据的 Transformer 变体：

- **基因集特征嵌入（FeatureEmbeding）**：通过 [customized_linear.py](scGAA/customized_linear.py) 中的 `CustomizedLinear` 层，利用二值掩码矩阵 `mask` 将每个基因仅连接到所属基因集，实现「基因 → 基因集」的稀疏映射，兼具生物学可解释性与计算效率。
- **双向多头自注意力（Attention）**：在常规注意力之外，额外计算垂直方向注意力并将二者融合，增强对基因集间关系的建模能力。
- **复门控注意力（ComplexGatedAttention）**：对 q、k、v 分别引入 `ComplexGate` 门控单元，进一步提升注意力选择性（可选模块）。
- **CLS token 分类**：借鉴 ViT 思路，在序列首部拼接可学习的 CLS token，以其最终表示作为细胞类型分类依据。
- **未知类型识别**：推理时若预测最大概率低于 `cutoff` 阈值，则标记为 `Unknown`，实现对未注释细胞类型的拒识。

## 关键参数说明

| 参数 | 说明 |
| --- | --- |
| `label_name` | `adata.obs` 中细胞类型标签列名 |
| `max_gs` | 基因集（gene set）最大数量 |
| `mask_ratio` | 掩码矩阵中基因—基因集连接的稀疏比例 |
| `n_unannotated` | 附加的全连接基因集数量，训练与预测需保持一致 |
| `embed_dim` | 基因集嵌入维度，训练与预测需一致 |
| `depth` | Transformer Block 层数，训练与预测需一致 |
| `num_heads` | 多头注意力头数，训练与预测需一致 |
| `cutoff` | 预测置信度阈值，低于该值判为 `Unknown` |

> 注意：预测时 `embed_dim`、`depth`、`num_heads`、`n_unannotated` 必须与训练时保持一致，否则无法正确加载权重。

## 数据格式

输入 / 输出均采用 [AnnData](https://anndata.readthedocs.io/)（`.h5ad`）格式：

- `adata.X`：基因表达矩阵（细胞 × 基因）
- `adata.obs['celltype']`：细胞类型标签（列名可由 `label_name` 指定）
- `adata.var_names`：基因名


