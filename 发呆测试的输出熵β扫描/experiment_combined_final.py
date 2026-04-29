"""
实验1扩展：发呆测试 + 输出熵分析（三条件对比）
同时记录隐藏状态L2范数和输出softmax熵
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
        all_logits = []
        
        for t in range(x.size(1)):
            xt = x[:, t:t+1, :]
            _, h = self.gru(xt, h)
            if noise_sequence is not None and noise_scale > 0:
                noise = noise_sequence[noise_step + t]
                h = h + noise_scale * noise.unsqueeze(0).unsqueeze(0)
            
            h_norm = h.squeeze().norm(p=2).item()
            all_h_norms.append(h_norm)
            
            logits = self.fc(h.squeeze(0))
            all_logits.append(logits.detach().cpu())
        
        output = self.fc(h.squeeze(0))
        return output, all_h_norms, all_logits

def train_model(model, train_loader, epochs=5, lr=0.001, device='cpu'):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            output, _, _ = model(x, noise_sequence=None, noise_scale=0)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        print(f"    Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    return model

def compute_entropy(logits):
    """计算softmax熵"""
    probs = torch.softmax(logits, dim=-1)
    # 避免log(0)
    probs = torch.clamp(probs, min=1e-10)
    entropy = -torch.sum(probs * torch.log(probs), dim=-1)
    return entropy.item()

def mind_wandering_test_with_entropy(model, noise_sequence, noise_scale, steps=500, device='cpu'):
    """
    修正版：也记录每一步的输出熵
    """
    model.eval()
    all_h_norms = []
    all_entropies = []
    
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
            
            logits = model.fc(h.squeeze(0))
            entropy = compute_entropy(logits)
            all_entropies.append(entropy)
    
    return all_h_norms, all_entropies

def run_experiment_combined():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    print(f"实验1扩展：发呆测试 + 输出熵分析")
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
            
            h_norms, entropies = mind_wandering_test_with_entropy(
                model, noise, cond_params['noise_scale'],
                steps=n_steps, device=device
            )
            
            mean_h = np.mean(h_norms)
            std_h = np.std(h_norms)
            mean_ent = np.mean(entropies)
            std_ent = np.std(entropies)
            
            print(f"H范数波动={std_h:.3f}, 输出熵均值={mean_ent:.3f}")
            
            cond_results.append({
                'seed': seed,
                'h_norms': h_norms,
                'entropies': entropies,
                'h_std': std_h,
                'ent_mean': mean_ent,
                'ent_std': std_ent
            })
        
        all_results[cond_name] = cond_results
    
    # ==================== 画图：双面板 ====================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = {'A_无噪声基线': 'gray', 'B_临界态_beta0.76': 'blue', 'C_非临界态_beta4.0': 'red'}
    labels = {'A_无噪声基线': 'No noise (Baseline)',
              'B_临界态_beta0.76': 'β=0.76 (Critical)',
              'C_非临界态_beta4.0': 'β=4.0 (Non-critical)'}
    
    # 图1：L2范数时间序列（取第一个种子）
    ax1 = axes[0, 0]
    for cond_name, cond_results in all_results.items():
        h_norms = cond_results[0]['h_norms']
        ax1.plot(range(len(h_norms)), h_norms, color=colors[cond_name],
                label=labels[cond_name], alpha=0.8, linewidth=1.5)
    ax1.set_xlabel('Time Step', fontsize=12)
    ax1.set_ylabel('L2 Norm of Hidden State', fontsize=12)
    ax1.set_title('(a) Activity Time Series', fontsize=14)
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    
    # 图2：输出熵时间序列（取第一个种子）
    ax2 = axes[0, 1]
    for cond_name, cond_results in all_results.items():
        entropies = cond_results[0]['entropies']
        ax2.plot(range(len(entropies)), entropies, color=colors[cond_name],
                label=labels[cond_name], alpha=0.8, linewidth=1.5)
    ax2.set_xlabel('Time Step', fontsize=12)
    ax2.set_ylabel('Output Entropy (softmax)', fontsize=12)
    ax2.set_title('(b) Output Entropy Time Series', fontsize=14)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    
    # 图3：波动性柱状图（核心证据1）
    ax3 = axes[1, 0]
    cond_names_short = ['No noise\n(Baseline)', 'β=0.76\n(Critical)', 'β=4.0\n(Non-critical)']
    bar_colors = ['gray', 'blue', 'red']
    
    h_stds = []
    for cond_name, cond_results in all_results.items():
        stds = [r['h_std'] for r in cond_results]
        h_stds.append([np.mean(stds), np.std(stds)])
    
    x = np.arange(len(cond_names_short))
    ax3.bar(x, [s[0] for s in h_stds], color=bar_colors, alpha=0.7, edgecolor='black')
    ax3.errorbar(x, [s[0] for s in h_stds], yerr=[s[1] for s in h_stds],
                 fmt='none', ecolor='black', capsize=5)
    for i, (s, _) in enumerate(h_stds):
        ax3.text(i, s + 0.02, f'{s:.3f}', ha='center', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(cond_names_short, fontsize=11)
    ax3.set_ylabel('Std of L2 Norm (Fluctuation)', fontsize=12)
    ax3.set_title('(c) Internal Fluctuation', fontsize=14)
    ax3.grid(axis='y', alpha=0.3)
    
    # 图4：输出熵柱状图（核心证据2）
    ax4 = axes[1, 1]
    ent_means = []
    for cond_name, cond_results in all_results.items():
        means = [r['ent_mean'] for r in cond_results]
        ent_means.append([np.mean(means), np.std(means)])
    
    ax4.bar(x, [s[0] for s in ent_means], color=bar_colors, alpha=0.7, edgecolor='black')
    ax4.errorbar(x, [s[0] for s in ent_means], yerr=[s[1] for s in ent_means],
                 fmt='none', ecolor='black', capsize=5)
    for i, (s, _) in enumerate(ent_means):
        ax4.text(i, s + 0.02, f'{s:.3f}', ha='center', fontsize=12, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(cond_names_short, fontsize=11)
    ax4.set_ylabel('Mean Output Entropy', fontsize=12)
    ax4.set_title('(d) Output Diversity (Entropy)', fontsize=14)
    ax4.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('experiment_combined_results.png', dpi=150)
    plt.show()
    
    # ==================== 汇总表 ====================
    print(f"\n{'='*70}")
    print("汇总结果")
    print(f"{'='*70}")
    print(f"{'条件':<25} {'L2波动性':>12} {'输出熵':>12}")
    print(f"{'-'*52}")
    
    for cond_name, cond_results in all_results.items():
        h_stds = [r['h_std'] for r in cond_results]
        ent_means = [r['ent_mean'] for r in cond_results]
        print(f"{cond_name:<25} {np.mean(h_stds):>12.3f} {np.mean(ent_means):>12.3f}")
    
    # 关键对比
    baseline_h_std = np.mean([r['h_std'] for r in all_results['A_无噪声基线']])
    critical_h_std = np.mean([r['h_std'] for r in all_results['B_临界态_beta0.76']])
    baseline_ent = np.mean([r['ent_mean'] for r in all_results['A_无噪声基线']])
    critical_ent = np.mean([r['ent_mean'] for r in all_results['B_临界态_beta0.76']])
    
    print(f"\n★ L2波动性: β=0.76 / 基线 = {critical_h_std / baseline_h_std:.1f}倍")
    print(f"★ 输出熵: β=0.76 / 基线 = {critical_ent / baseline_ent:.2f}倍")
    
    return all_results

if __name__ == "__main__":
    results = run_experiment_combined()
    print("\n实验完成！图表已保存为 experiment_combined_results.png")