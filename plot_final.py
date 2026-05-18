import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

models = ['SimpleMLP', 'LeNet-5', 'DeeperCNN', 'MobileNetV3']
accuracies = [97.65, 98.80, 99.10, 97.64]
colors = ['#FFA726', '#4CAF50', '#1976D2', '#AB47BC']

plt.figure(figsize=(10, 6))
bars = plt.bar(models, accuracies, color=colors, width=0.6)

for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
             f'{acc}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.ylabel('准确率 (%)')
plt.title('四种模型在 MNIST 测试集上的准确率对比')
plt.ylim(96.5, 99.8)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.show()