"""
图3：抗干扰测试 —— 扰动前后隐藏状态恢复曲线
生成 β=0.76 和 β=4.0 两条对比曲线
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

def generate_colored_noise(length, beta, device='cpu'):
    f = np.fft.rfftfreq(length)
    f[0] = 0.01
    white_noise_fft = np.fft.rfft(np.random.randn(length))
    scaling = 1.0 / (f ** (beta / 2.0))
    scaling[0] = 0
    colored_fft = white_noise_fft * scaling
    colored_noise = np.fft.irfft(colored_fft, n=length)
    colored_noise = colored_noise / np.std(colored_noise)
    return torch.tensor(colored_noise, dtype=torch.float32, device=device)

class GRUWithNoiseInjection(nn.Module):
    def __init__(self, input_size=784, hidden_size=256, output_size=10):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, noise_sequence=None, noise_step=0, noise_scale=0.0):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        batch_size = x.size(0)
        h = torch.zeros(1, batch_size, self.hidden_size, device=x.device)
        for t in range(x.size(1)):
            xt = x[:, t:t+1, :]
            _, h = self.gru(xt, h)
            if noise_sequence is not None and noise_scale > 0:
                noise = noise_sequence[noise_step + t]
                h = h + noise_scale * noise.unsqueeze(0).unsqueeze(0)
        output = self.fc(h.squeeze(0))
        return output

def train_model(model, train_loader, epochs=5, lr=0.001, device='cpu'):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            output = model(x, noise_sequence=None, noise_scale=0)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
    return model

def resilience_test(model, noise_sequence, noise_scale, device='cpu',
                    warmup_steps=20, perturb_std=5.0, recovery_steps=20):
    """
    抗干扰测试：
    - 前 warmup_steps 步：零输入稳定运行
    - 第 warmup_steps+1 步：注入高强度扰动
    - 后 recovery_steps 步：零输入观察恢复
    返回每一步的L2范数
    """
    model.eval()
    all_h_norms = []
    batch_size = 1
    h = torch.zeros(1, batch_size, model.hidden_size, device=device)
    
    with torch.no_grad():
        for step in range(warmup_steps):
            xt = torch.zeros(batch_size, 1, 784, device=device)
            _, h = model.gru(xt, h)
            if noise_sequence is not None and noise_scale > 0:
                noise = noise_sequence[step]
                h = h + noise_scale * noise.unsqueeze(0).unsqueeze(0)
            all_h_norms.append(h.squeeze().norm(p=2).item())
        
        # 注入扰动
        perturbation = torch.randn(1, 1, model.hidden_size, device=device) * perturb_std
        h = h + perturbation
        all_h_norms.append(h.squeeze().norm(p=2).item())
        
        # 恢复阶段
        for step in range(recovery_steps):
            xt = torch.zeros(batch_size, 1, 784, device=device)
            _, h = model.gru(xt, h)
            if noise_sequence is not None and noise_scale > 0:
                noise = noise_sequence[warmup_steps + 1 + step]
                h = h + noise_scale * noise.unsqueeze(0).unsqueeze(0)
            all_h_norms.append(h.squeeze().norm(p=2).item())
    
    return all_h_norms

# ==================== 主程序 ====================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"使用设备: {device}")

# 加载数据
print("加载MNIST...")
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
train_loader = DataLoader(
    TensorDataset(train_dataset.data[:10000].float().view(-1, 784) / 255.0,
                  train_dataset.targets[:10000]),
    batch_size=64, shuffle=True
)

# 两个条件
conditions = {
    'β=0.76 (Critical)': {'beta': 0.76, 'noise_scale': 0.1},
    'β=4.0 (Non-critical)': {'beta': 4.0, 'noise_scale': 0.01},
}

total_steps = 20 + 1 + 20  # 预热 + 扰动 + 恢复
colors = {'β=0.76 (Critical)': 'blue', 'β=4.0 (Non-critical)': 'red'}

plt.figure(figsize=(10, 5))

for cond_name, params in conditions.items():
    print(f"运行: {cond_name}...")
    set_seed(42)
    
    # 生成噪声
    noise_raw = generate_colored_noise(total_steps + 100, params['beta'], device)
    noise = noise_raw[:total_steps].unsqueeze(1).repeat(1, 256)
    
    # 训练模型
    model = GRUWithNoiseInjection().to(device)
    model = train_model(model, train_loader, epochs=5, device=device)
    
    # 抗干扰测试
    h_norms = resilience_test(
        model, noise, params['noise_scale'], device=device,
        warmup_steps=20, perturb_std=5.0, recovery_steps=20
    )
    
    # 画曲线
    steps = list(range(len(h_norms)))
    plt.plot(steps, h_norms, color=colors[cond_name], linewidth=2, label=cond_name, alpha=0.85)

# 标注扰动时刻
plt.axvline(x=20, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
plt.text(20.2, plt.ylim()[1] * 0.9, 'Perturbation\ninjected', fontsize=11, color='black')

plt.xlabel('Time Step', fontsize=14)
plt.ylabel('L2 Norm of Hidden State', fontsize=14)
plt.title('Resilience Test: Recovery from Strong Perturbation', fontsize=16)
plt.legend(fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('resilience_test_figure3.png', dpi=150)
plt.show()

print("\n图3已保存为 resilience_test_figure3.png")