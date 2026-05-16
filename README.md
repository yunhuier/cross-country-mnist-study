# 手写数字识别模型的跨域泛化能力研究

## 📌 项目简介
本项目为《人工智能基础》课程任务，探究**不同数据来源（域偏移）对手写数字识别模型性能的影响**。  
使用经典 **LeNet-5（卷积神经网络）** 与 **SimpleMLP（全连接网络）** 两种模型，在 **MNIST** 数据集上训练，并在 **USPS** 数据集上测试其跨域泛化能力。  
同时对比了**数据增强**（随机旋转、平移、透视）对模型在目标域上表现的提升效果。

## 📁 项目结构

mnist-study/
├── data/ # 数据集（MNIST + USPS，已通过 .gitignore 忽略）
├── train_lenet.py # 训练原始 LeNet-5
├── train_lenet_aug.py # 训练数据增强 LeNet-5
├── train_mlp.py # 训练原始 SimpleMLP
├── train_mlp_aug.py # 训练数据增强 SimpleMLP
├── test_lenet_usps.py # 测试原始 LeNet-5 在 USPS 上的准确率
├── test_lenet_aug_usps.py # 测试增强 LeNet-5 在 USPS 上的准确率
├── test_mlp_usps.py # 测试原始 SimpleMLP 在 USPS 上的准确率
├── test_mlp_aug_usps.py # 测试增强 SimpleMLP 在 USPS 上的准确率
├── plot_final.py # 生成准确率对比柱状图
├── final_comparison.png # 准确率对比图
├── requirements.txt # Python 依赖列表
├── .gitignore # Git 忽略规则
└── README.md # 本文件

text

```
## ⚙️ 环境依赖
- Python 3.8+
- PyTorch
- torchvision
- numpy
- matplotlib

安装方式：
```bash
pip install -r requirements.txt
```



## 🚀 快速复现实验

### 1. 训练模型（依次运行四个训练脚本）

bash

```
python train_lenet.py        # LeNet-5（无增强）
python train_lenet_aug.py    # LeNet-5（数据增强）
python train_mlp.py          # SimpleMLP（无增强）
python train_mlp_aug.py      # SimpleMLP（数据增强）
```



> 每个脚本训练结束后会自动保存对应的 `.pth` 模型文件。

### 2. 在 USPS 上测试跨域准确率

bash

```
python test_lenet_usps.py    # LeNet-5（无增强）
python test_lenet_aug_usps.py# LeNet-5（增强）
python test_mlp_usps.py      # SimpleMLP（无增强）
python test_mlp_aug_usps.py  # SimpleMLP（增强）
```



终端会打印出各模型在 USPS 测试集上的准确率。

### 3. 生成对比图

bash

```
python plot_final.py
```



运行后会生成 `final_comparison.png`，展示四个模型在 MNIST 和 USPS 上的准确率对比。

## 📊 实验结果

| 模型                  | MNIST（源域） | USPS（目标域） | 跨域下降 |
| :-------------------- | :------------ | :------------- | :------- |
| LeNet-5（无增强）     | 98.74%        | 73.34%         | 25.40%   |
| LeNet-5（数据增强）   | 98.17%        | 74.84%         | 23.33%   |
| SimpleMLP（无增强）   | 98.05%        | 44.15%         | 53.90%   |
| SimpleMLP（数据增强） | 97.61%        | 65.17%         | 32.44%   |

[https://final_comparison.png](https://final_comparison.png/)

### 主要发现

1. **模型结构对鲁棒性影响显著**：卷积网络（LeNet-5）比全连接网络（SimpleMLP）更能适应书写风格和图像质量的变化。
2. **数据增强能有效缓解域偏移**：尤其对全连接网络提升幅度达 +21%（44.15% → 65.17%）。
3. **跨域性能仍是挑战**：即使采用数据增强，模型在真实邮件数字上的准确率仍远低于实验室环境，说明训练数据多样性至关重要。

## 👤 作者

- **姓名**：晕会儿
- **学号**：25120358（上海大学 人工智能专业）
- **课程**：人工智能基础
- **日期**：2026年5月

## 📄 许可

本项目仅用于课程学习，数据及模型代码可自由使用。
