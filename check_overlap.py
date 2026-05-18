"""验证 MNIST 训练集与测试集是否存在重叠样本"""
from torchvision import datasets

train = datasets.MNIST(root="./data", train=True, download=False)
test = datasets.MNIST(root="./data", train=False, download=False)

train_vecs = train.data.numpy().reshape(60000, -1)
test_vecs = test.data.numpy().reshape(10000, -1)

train_set = set(map(tuple, train_vecs))
test_set = set(map(tuple, test_vecs))
overlap = train_set & test_set

print(f"训练集样本数: {len(train_vecs)}")
print(f"测试集样本数: {len(test_vecs)}")
print(f"重合样本数: {len(overlap)}")
print("结论：两集合完全独立" if len(overlap) == 0 else "存在重合！")