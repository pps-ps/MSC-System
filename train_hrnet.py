import os
import torch
import numpy as np
import random
import glob
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.dataset import KneeDataset
from src.model import KneePoseModel
from src.loss import WingLoss

# ==========================================
# 🔥 核心配置 CONFIG
# ==========================================
CONFIG = {
    'project_name': 'HRNet_W32_1024_Pro', 
    'model_name': 'hrnet_w32',
    'img_size': (1024, 1024), 
    'batch_size': 16,          
    'epochs': 300,             
    'lr': 1e-3,
    'train_split': 0.8,        # 
    'num_workers': 8,          
    'device': 'cuda'
}

def seed_everything(seed=42):
    """固定所有随机数种子，保证实验的绝对可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False # 进一步确保每次卷积计算方式一致

def train():
    seed_everything(42) # 随机种子保持 42 不变
    os.makedirs('logs', exist_ok=True)
    writer = SummaryWriter(f"logs/{CONFIG['project_name']}")
    
    # ------------------ 1. 数据清洗与校验 ------------------
    raw_files = glob.glob('data/images/*.jpg') + glob.glob('data/images/*.png')
    valid_names = []
    
    print("🧹 [Phase 1] 正在执行数据完整性校验...")
    for f in raw_files:
        name = os.path.basename(f).split('.')[0]
        json_path = os.path.join('data/labels', name + '.json')
        if os.path.exists(json_path):
            valid_names.append(name)
    
    if len(valid_names) == 0:
        raise ValueError("❌ 致命错误: 未在指定路径找到成对的图像与标签数据！")
    print(f"✅ 校验通过，有效数据: {len(valid_names)} 张")

    # ------------------ 2. 数据集严格切分 (8:2) ------------------
    random.shuffle(valid_names)
    split_idx = int(len(valid_names) * CONFIG['train_split'])
    train_files = valid_names[:split_idx]
    val_files = valid_names[split_idx:]
    
    print(f"🔥 [Phase 2] 数据集切分完成 -> 训练集: {len(train_files)} 张 | 验证集: {len(val_files)} 张")
    
    # ------------------ 3. 构建数据加载器 (DataLoader) ------------------
    train_ds = KneeDataset('data/images', 'data/labels', train_files, mode='train', input_size=CONFIG['img_size'])
    val_ds = KneeDataset('data/images', 'data/labels', val_files, mode='val', input_size=CONFIG['img_size'])
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=CONFIG['batch_size'], 
        shuffle=True, 
        num_workers=CONFIG['num_workers'], 
        pin_memory=True, 
        drop_last=True 
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=CONFIG['batch_size'], 
        shuffle=False, 
        num_workers=CONFIG['num_workers'], 
        pin_memory=True
    )
    
    # =======================================================
    # 🔥 拓扑结构与多卡并行策略
    # =======================================================
    print(f"🚀 正在实例化模型: {CONFIG['model_name']}...")
    model = KneePoseModel(num_kpts=10) 
    model = model.to(CONFIG['device'])

    if torch.cuda.device_count() > 1:
        print(f"🔥 并行加速启动：已激活 {torch.cuda.device_count()} 张 GPU (DataParallel)")
        model = torch.nn.DataParallel(model)

    criterion = WingLoss()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'], eta_min=1e-5)
    scaler = GradScaler() 
    
    best_loss = float('inf')
    
    # ------------------ 4. 核心训练循环 ------------------
    for epoch in range(CONFIG['epochs']):
        model.train()
        train_losses = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}", leave=False)
        
        for batch_idx, (imgs, targets, weights) in enumerate(pbar):
            imgs = imgs.to(CONFIG['device'])
            targets = targets.to(CONFIG['device'])
            weights = weights.to(CONFIG['device'])
            
            # [诊断探针保留，用于监控梯度异常]
            if epoch == 0 and batch_idx == 0:
                print("\n" + "="*40)
                print("🛑 【初始状态诊断探针】")
                print(f"1. Target Max: {targets.max().item():.4f}")
                print(f"2. Weight Mean: {weights.mean().item():.4f}")
                print("="*40)

            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                preds = model(imgs)
                loss = criterion(preds, targets, weights)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_losses.append(loss.item())
            pbar.set_postfix({'loss': f"{loss.item():.6f}"})
            
        scheduler.step()
        
        # ------------------ 5. 严格验证流 ------------------
        model.eval()
        val_losses = []
        with torch.no_grad():
            for imgs, targets, weights in val_loader:
                imgs = imgs.to(CONFIG['device'])
                targets = targets.to(CONFIG['device'])
                weights = weights.to(CONFIG['device'])
                
                # [修复] 验证过程亦采用 AMP 上下文，确保与训练阶段数值分布严格同态
                with torch.amp.autocast('cuda'):
                    preds = model(imgs)
                    loss = criterion(preds, targets, weights)
                val_losses.append(loss.item())
                
        avg_train = np.mean(train_losses)
        avg_val = np.mean(val_losses) if val_losses else 0.0
        
        writer.add_scalar('Loss/Train', avg_train, epoch)
        writer.add_scalar('Loss/Val', avg_val, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        print(f"Epoch {epoch+1}: Train={avg_train:.6f}, Val={avg_val:.6f}")
        
        # ------------------ 6. 最优解保存机制 ------------------
        if avg_val < best_loss:
            best_loss = avg_val
            # [核心修复] 剥离 DataParallel 容器外壳，仅保存纯净的模型权重字典
            model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
            torch.save(model_to_save.state_dict(), "newbest_model.pth")
            print("   >>> 💾 最优状态已锚定并写入硬盘 (Best Model Saved)!")
            
    writer.close()

if __name__ == '__main__':
    train()