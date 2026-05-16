"""测试 SimpleMLP (数据增强) 在 USPS 上的准确率"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

model = SimpleMLP()
model.load_state_dict(torch.load('mlp_aug.pth', map_location='cpu'))
model.eval()
print("已加载 SimpleMLP (增强) 模型")

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))   # 关键！
])

usps_test = datasets.USPS(root='./data', train=False, download=False, transform=transform)
usps_loader = DataLoader(usps_test, batch_size=1000, shuffle=False)

correct = 0
total = 0
with torch.no_grad():
    for images, labels in usps_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"SimpleMLP (增强) 在 USPS 上的准确率: {100 * correct / total:.2f}%")