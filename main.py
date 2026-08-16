import scipy as sp
import scGAA
import scanpy as sc
import omicverse as ov
import numpy as np
import pandas as pd
import warnings
import os
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.colors as colors
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

save_dir = "scGAA_plots"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 加载数据
train_adata = sc.read('data/train_adata.h5ad')
test_adata = sc.read('data/test_adata.h5ad')

# 训练模型
# scGAA.train(train_adata, None, label_name='celltype', epochs=10)

# 加载模型并预测
model_weight_path = 'None/model-3.pth'
new_adata = scGAA.pre(test_adata, model_weight_path = model_weight_path,project='None')

# 计算评估指标
from sklearn import metrics
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(new_adata.obs['celltype'].values, new_adata.obs['Prediction'].values)
print("Accuracy: ", accuracy)

from sklearn.metrics import f1_score
f1 = f1_score(new_adata.obs['celltype'].values, new_adata.obs['Prediction'].values, average='macro')
print(f"F1 Score: {f1}")

test_adata.obs['Prediction'] = new_adata.obs['Prediction']

# 数据预处理用于可视化
sc.pp.scale(test_adata, max_value=10)
sc.tl.pca(test_adata, svd_solver='arpack')
sc.pp.neighbors(test_adata, n_neighbors=10, n_pcs=30)
sc.tl.umap(test_adata)
sc.tl.tsne(test_adata)

#保存真实细胞类型UMAP图
fig, ax = plt.subplots(figsize=(6,6))
sc.pl.embedding(test_adata,
    basis="X_umap",
    color=['celltype'],title='celltype',
    show=False,
    size=10,
    frameon='small',
    # palette=ov.utils.blue_color[2:4]+ov.utils.green_color[4:6]+ov.utils.orange_color[:],
    ax=ax
)
# 保存图片到指定目录，bbox_inches='tight'避免文字截断
plt.savefig(os.path.join(save_dir, "test_adata_celltype_umap.png"), dpi=300, bbox_inches='tight')
plt.close()  # 关闭画布释放内存

#保存预测细胞类型UMAP图
fig, ax = plt.subplots(figsize=(6,6))
sc.pl.embedding(test_adata,
    basis="X_umap",
    color=['Prediction'],title='scGAA Prediction',
    show=False,
    size=10,
    frameon='small',
    # palette=ov.utils.blue_color[2:4]+ov.utils.green_color[4:6]+ov.utils.orange_color[:],
    ax=ax
)
plt.savefig(os.path.join(save_dir, "test_adata_prediction_umap.png"), dpi=300, bbox_inches='tight')
plt.close()

#保存第一个混淆矩阵热图
encoder = LabelEncoder()
actual = new_adata.obs['celltype'].values
predicted = new_adata.obs['Prediction'].values
all_labels = np.concatenate([actual, predicted])
encoder.fit(all_labels)
actual_encoded = encoder.transform(actual)
predicted_encoded = encoder.transform(predicted)

sns.set(font_scale=1)
sns.set_style("white")
sns.despine()

matrix = confusion_matrix(actual_encoded, predicted_encoded)
matrix_normalized = matrix.astype('float') / matrix.sum(axis=1)[:, np.newaxis]

cell_type_labels = encoder.classes_
conf_norm_df = pd.DataFrame(matrix_normalized, index=cell_type_labels, columns=cell_type_labels)
mask = np.isclose(conf_norm_df.values, 0)

fig, ax = plt.subplots(figsize=(15, 15))
sns.heatmap(conf_norm_df, cmap='Reds', annot=True, fmt='.2f', mask=mask, ax=ax)
plt.title("Confusion Matrix (test_adata)", fontsize=16)
plt.savefig(os.path.join(save_dir, "test_adata_confusion_matrix.png"), dpi=300, bbox_inches='tight')
plt.close()

# 加载第二个测试数据集并预测
adata = sc.read('data/test.h5ad')
model_weight_path = 'None/model-3.pth'
new_adata = scGAA.pre(adata, model_weight_path = model_weight_path,project='None')
adata.obs['Prediction'] = new_adata.obs['Prediction']

# 计算第二个数据集的评估指标
accuracy = accuracy_score(new_adata.obs['celltype'].values, new_adata.obs['Prediction'].values)
print("Accuracy (test.h5ad): ", accuracy)
f1 = f1_score(new_adata.obs['celltype'].values, new_adata.obs['Prediction'].values, average='macro')
print(f"F1 Score (test.h5ad): {f1}")

# 预处理第二个数据集用于可视化
sc.pp.scale(adata, max_value=10)
sc.tl.pca(adata, svd_solver='arpack')
sc.pp.neighbors(adata, n_neighbors=10, n_pcs=40)
sc.tl.umap(adata)
sc.tl.tsne(adata)

#保存第二个数据集的UMAP对比图
mycolr1 = ["#AEC7E8","#C5B0D5","#9467BD","#98DF8A","#2CA02C",
          "#F7B6D2","#E377C2","#DBDB8D","#BCBD22","#C49C94","#1F77B4"]

sc.pl.embedding(adata,
                basis='X_umap',
                color=[ "celltype","Prediction"],
                title=['Cell types','Prediction'],
                palette=mycolr1,
                wspace=0.6,
                show=False,  # 关闭自动显示，改为手动保存
                frameon='small'
)
plt.savefig(os.path.join(save_dir, "test_h5ad_umap_comparison.png"), dpi=300, bbox_inches='tight')
plt.close()

# 保存第二个数据集的混淆矩阵热图
encoder = LabelEncoder()
actual = new_adata.obs['celltype'].values
predicted = new_adata.obs['Prediction'].values
all_labels = np.concatenate([actual, predicted])
encoder.fit(all_labels)
actual_encoded = encoder.transform(actual)
predicted_encoded = encoder.transform(predicted)

sns.set(font_scale=1)
sns.set_style("white")
sns.despine()

matrix = confusion_matrix(actual_encoded, predicted_encoded)
matrix_normalized = matrix.astype('float') / matrix.sum(axis=1)[:, np.newaxis]
cell_type_labels = encoder.classes_
conf_norm_df = pd.DataFrame(matrix_normalized, index=cell_type_labels, columns=cell_type_labels)
mask = np.isclose(conf_norm_df.values, 0)

fig, ax = plt.subplots(figsize=(15, 15))
sns.heatmap(conf_norm_df, cmap='Reds', annot=True, fmt='.2f', mask=mask, ax=ax)
plt.title("Confusion Matrix (test.h5ad)", fontsize=16)
plt.savefig(os.path.join(save_dir, "test_h5ad_confusion_matrix.png"), dpi=300, bbox_inches='tight')
plt.close()

print(f"所有图片已保存到本地目录：{os.path.abspath(save_dir)}")