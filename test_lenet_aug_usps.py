"""测试 LeNet-5 (数据增强) 在 USPS 上的准确率"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 16 * 4 * 4)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = LeNet5()
model.load_state_dict(torch.load('lenet_aug.pth', map_location='cpu'))
model.eval()
print("已加载 LeNet-5 (增强) 模型")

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

print(f"LeNet-5 (增强) 在 USPS 上的准确率: {100 * correct / total:.2f}%")