import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['FangSong']
matplotlib.rcParams['axes.unicode_minus'] = False  # 防止负号显示问题

models = ['LeNet-5\n(无增强)', 'LeNet-5\n(增强)', 'SimpleMLP\n(无增强)', 'SimpleMLP\n(增强)']
mnist_acc = [98.74, 98.17, 98.05, 97.61]
usps_acc = [73.34, 74.84, 44.15, 65.17]

x = range(len(models))
width = 0.35

plt.figure(figsize=(10, 6))
plt.bar([i - width/2 for i in x], mnist_acc, width, label='MNIST (源域)', color='#4CAF50')
plt.bar([i + width/2 for i in x], usps_acc, width, label='USPS (目标域)', color='#FF5722')

for i, (m, u) in enumerate(zip(mnist_acc, usps_acc)):
    plt.text(i - width/2, m + 0.5, f'{m}%', ha='center', fontsize=9)
    plt.text(i + width/2, u + 0.5, f'{u}%', ha='center', fontsize=9)

plt.xticks(x, models)
plt.ylabel('准确率 (%)')
plt.title('不同模型在 MNIST 与 USPS 上的准确率对比')
plt.legend()
plt.tight_layout()
plt.savefig('final_comparison.png', dpi=150)
plt.show()