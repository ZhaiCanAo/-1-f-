"""
实验1：发呆测试（三条件对比）——最终修正版
改用标准差作为核心指标，不再依赖基线归零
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
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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
        all_h_norms = []
        for t in range(x.size(1)):
            xt = x[:, t:t+1, :]
            _, h = self.gru(xt, h)
            if noise_sequence is not None and noise_scale > 0:
                noise = noise_sequence[noise_step + t]
                h = h + noise_scale * noise.unsqueeze(0).unsqueeze(0)
            h_norm = h.squeeze().norm(p=2).item()
            all_h_norms.append(h_norm)
        output = self.fc(h.squeeze(0))
        return output, all_h_norms

def train_model(model, train_loader, epochs=5, lr=0.001, device='cpu'):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            output, _ = model(x, noise_sequence=None, noise_scale=0)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    return model

def mind_wandering_test(model, noise_sequence, noise_scale, steps=500, device='cpu'):
    model.eval()
    all_h_norms = []
    batch_size = 1
    h = torch.zeros(1, batch_size, model.hidden_size, device=device)
    
    with torch.no_grad():
        for t in range(steps):
            xt = torch.zeros(batch_size, 1, 784, device=device)
            _, h = model.gru(xt, h)
            
            if noise_sequence is not None and noise_scale > 0:
                noise = noise_sequence[t]
                h = h + noise_scale * noise.unsqueeze(0).unsqueeze(0)
            
            h_norm = h.squeeze().norm(p=2).item()
            all_h_norms.append(h_norm)
    
    return all_h_norms

def run_experiment_1():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    print(f"核心指标：隐藏状态L2范数的标准差（波动性）")
    print()
    
    print("加载MNIST数据...")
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
    
    conditions = {
        'A_无噪声基线': {'beta': None, 'noise_scale': 0.0},
        'B_临界态_beta0.76': {'beta': 0.76, 'noise_scale': 0.1},
        'C_非临界态_beta4.0': {'beta': 4.0, 'noise_scale': 0.01},
    }
    
    n_seeds = 10
    n_steps = 500
    all_results = {}
    
    for cond_name, cond_params in conditions.items():
        print(f"\n{'='*60}")
        print(f"条件: {cond_name}")
        print(f"{'='*60}")
        
        cond_results = []
        
        for seed in range(n_seeds):
            print(f"  Seed {seed+1}/{n_seeds}...", end=' ')
            set_seed(seed)
            
            if cond_params['beta'] is not None:
                noise_raw = generate_colored_noise(n_steps + 100, cond_params['beta'], device)
                noise = noise_raw[:n_steps].unsqueeze(1).repeat(1, 256)
            else:
                noise = None
            
            model = GRUWithNoiseInjection().to(device)
            model = train_model(model, train_loader, epochs=5, device=device)
            
            h_norms = mind_wandering_test(
                model, noise, cond_params['noise_scale'],
                steps=n_steps, device=device
            )
            
            mean_norm = np.mean(h_norms)
            std_norm = np.std(h_norms)
            
            print(f"均值={mean_norm:.3f}, 标准差={std_norm:.3f}")
            
            cond_results.append({
                'seed': seed,
                'h_norms': h_norms,
                'mean': mean_norm,
                'std': std_norm
            })
        
        all_results[cond_name] = cond_results
    
    # ==================== 画图 ====================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 图1：时间序列曲线
    ax1 = axes[0]
    colors = {'A_无噪声基线': 'gray', 'B_临界态_beta0.76': 'blue', 'C_非临界态_beta4.0': 'red'}
    labels = {'A_无噪声基线': 'No noise (Baseline)',
              'B_临界态_beta0.76': 'β=0.76 (Critical)',
              'C_非临界态_beta4.0': 'β=4.0 (Non-critical)'}
    
    for cond_name, cond_results in all_results.items():
        h_norms = cond_results[0]['h_norms']
        ax1.plot(range(len(h_norms)), h_norms, color=colors[cond_name],
                label=labels[cond_name], alpha=0.8, linewidth=1.5)
    
    ax1.set_xlabel('Time Step', fontsize=12)
    ax1.set_ylabel('L2 Norm of Hidden State', fontsize=12)
    ax1.set_title('Mind-Wandering Test: Activity Time Series', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)
    
    # 图2：标准差柱状图（核心证据）
    ax2 = axes[1]
    cond_names_short = ['No noise\n(Baseline)', 'β=0.76\n(Critical)', 'β=4.0\n(Non-critical)']
    bar_colors = ['gray', 'blue', 'red']
    
    means_list = []
    stds_list = []
    for cond_name, cond_results in all_results.items():
        stds = [r['std'] for r in cond_results]
        means_list.append(np.mean([r['mean'] for r in cond_results]))
        stds_list.append([np.mean(stds), np.std(stds)])
    
    x = np.arange(len(cond_names_short))
    bars = ax2.bar(x, [s[0] for s in stds_list], color=bar_colors, alpha=0.7, edgecolor='black')
    ax2.errorbar(x, [s[0] for s in stds_list], yerr=[s[1] for s in stds_list], 
                 fmt='none', ecolor='black', capsize=5)
    
    # 在柱子上标注数值
    for i, (bar, std_val) in enumerate(zip(bars, stds_list)):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{std_val[0]:.3f}', ha='center', fontsize=11, fontweight='bold')
    
    ax2.set_xticks(x)
    ax2.set_xticklabels(cond_names_short, fontsize=11)
    ax2.set_ylabel('Std of L2 Norm (Fluctuation)', fontsize=12)
    ax2.set_title('Mind-Wandering Test: Internal Fluctuation', fontsize=14)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('mind_wandering_result_final.png', dpi=150)
    plt.show()
    
    # ==================== 汇总表 ====================
    print(f"\n{'='*65}")
    print("汇总结果：发呆测试")
    print(f"{'='*65}")
    print(f"{'条件':<25} {'均值':>10} {'标准差(波动性)':>18}")
    print(f"{'-'*55}")
    for cond_name, cond_results in all_results.items():
        means = [r['mean'] for r in cond_results]
        stds = [r['std'] for r in cond_results]
        mean_std = np.mean(stds)
        std_of_stds = np.std(stds)
        print(f"{cond_name:<25} {np.mean(means):>10.3f} {mean_std:>12.3f} ± {std_of_stds:.3f}")
    
    # 关键对比
    baseline_stds = [r['std'] for r in all_results['A_无噪声基线']]
    critical_stds = [r['std'] for r in all_results['B_临界态_beta0.76']]
    ratio = np.mean(critical_stds) / np.mean(baseline_stds)
    print(f"\n★ 关键发现：β=0.76的波动性是基线的 {ratio:.1f} 倍")
    
    return all_results

if __name__ == "__main__":
    results = run_experiment_1()
    print("\n实验1最终版完成！图表已保存为 mind_wandering_result_final.png")