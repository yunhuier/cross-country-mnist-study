# 手写数字识别中不同模型架构的性能对比

## 📌 项目简介
本项目为《人工智能基础》课程实验，探究**不同神经网络架构在 MNIST 手写数字识别任务上的性能差异**。  
实验选取了四种具有代表性的模型，从最简单到较复杂依次为：

- **SimpleMLP**：三层全连接网络，作为朴素基线
- **LeNet-5**：经典卷积神经网络，专为手写数字设计
- **DeeperCNN**：三层卷积的加宽加深版本，探索更大容量的效果
- **MobileNetV3-Small**：现代轻量级 CNN（针对 MNIST 改编），观察先进架构在小任务上的表现

所有模型在相同条件下训练 5 个 epoch，统一使用 Adam 优化器和交叉熵损失，仅使用 MNIST 官方训练集和测试集，**无数据增强、无迁移学习**。

## 📁 项目结构



mnist-study/
├── data/ # MNIST 数据集（已通过 .gitignore 忽略）
├── train_mlp.py # 训练 SimpleMLP 并评估
├── train_lenet.py # 训练 LeNet-5 并评估
├── train_cnn_deeper.py # 训练 DeeperCNN 并评估
├── train_mobilenet.py # 训练 MobileNetV3-Small 并评估
├── mlp.pth # SimpleMLP 模型权重
├── lenet.pth # LeNet-5 模型权重
├── cnn_deeper.pth # DeeperCNN 模型权重
├── mobilenet.pth # MobileNetV3-Small 模型权重
├── plot_final.py # 生成四模型准确率对比柱状图
├── model_comparison.png # 准确率对比图
├── requirements.txt # Python 依赖列表
├── .gitignore # Git 忽略规则
└── README.md # 本文件

> **注意**：每个训练脚本内部已包含测试环节，训练完成后会直接在终端输出 MNIST 测试集上的准确率，无需额外测试脚本。

## ⚙️ 环境依赖
- Python 3.8+
- PyTorch ≥ 1.9
- torchvision ≥ 0.10
- matplotlib
- numpy

安装方式：
```bash
pip install torch torchvision matplotlib numpy
```



## 🚀 快速复现实验

### 1. 依次运行四个训练脚本

bash

```
python train_mlp.py            # SimpleMLP
python train_lenet.py          # LeNet-5
python train_cnn_deeper.py     # DeeperCNN
python train_mobilenet.py      # MobileNetV3-Small
```



每个脚本训练约 1-3 分钟（CPU），结束后终端会打印该模型在 MNIST 测试集上的最终准确率。

### 2. 生成对比图

bash

```
python plot_final.py
```



运行后会生成 `model_comparison.png`，展示四个模型准确率的柱状对比。

## 📊 实验结果

| 模型              | MNIST 测试准确率 | 参数量（约） | 架构特点               |
| :---------------- | :--------------- | :----------- | :--------------------- |
| SimpleMLP         | 97.65%           | 26 万        | 纯全连接，无空间先验   |
| LeNet-5           | 98.80%           | 6 万         | 经典 CNN，2 层卷积     |
| DeeperCNN         | 99.10%           | 12 万        | 3 层卷积，更深更宽     |
| MobileNetV3-Small | 97.64%           | 150 万       | 现代轻量 CNN，结构冗余 |

[https://model_comparison.png](https://model_comparison.png/)

### 主要发现

1. **模型结构至关重要**：DeeperCNN 以 99.10% 领先，SimpleMLP 和 MobileNet 则明显落后。
2. **大模型未必更好**：MobileNetV3-Small 参数量是 LeNet-5 的 25 倍，准确率反而更低，说明模型需与任务规模匹配。
3. **经典永不过时**：LeNet-5 仅用 6 万参数即达 98.80%，堪称该任务性价比之王。

## 👤 作者

- **姓名**：晕会儿
- **学号**：25120358
- **课程**：人工智能基础
- **日期**：2026 年 5 月

## 📄 许可

本项目仅用于课程学习，数据及模型代码可自由使用。
