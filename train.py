import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import FinalModel

# ========== 配置 ==========
CLASS_NAMES = ["Grey spot", "healthy", "Macular", "mosaic"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 100
BATCH_SIZE = 32
LR = 1e-3
IMG_SIZE = 128

DATA_ROOT = "./dataset"  # 修改为你自己的数据集路径


# ========== 数据集 ==========
class TomatoLeafDataset(Dataset):
    def __init__(self, root, augment=False):
        self.samples = []
        self.labels = []
        for cls_name in CLASS_NAMES:
            cls_path = os.path.join(root, cls_name)
            if os.path.isdir(cls_path):
                for img in os.listdir(cls_path):
                    if img.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.samples.append(os.path.join(cls_path, img))
                        self.labels.append(CLASS_TO_IDX[cls_name])
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img = Image.open(self.samples[idx]).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))

        if self.augment and random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        tensor = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std
        return tensor, self.labels[idx]


# ========== 训练函数 ==========
def train_model(model, train_loader, val_loader, name):
    print(f"\n{'=' * 50}")
    print(f"训练: {name}")
    print(f"{'=' * 50}")

    model = model.to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        loop = tqdm(train_loader, desc=f'{name} Epoch {epoch}/{EPOCHS}')
        for x, y in loop:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
            loop.set_postfix(loss=f'{loss_sum / len(train_loader):.4f}',
                             acc=f'{100 * correct / total:.2f}%')

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)

        acc = 100 * correct / total
        print(f'{name} Epoch {epoch}: Val Acc = {acc:.2f}%')

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), f'best_{name}.pth')
            if name == "Full":
                torch.save(model.state_dict(), 'caspe_net.pth')
            print(f'>>> 保存最佳模型 ({best_acc:.2f}%) <<<')

    return best_acc


# ========== 主程序 ==========
if __name__ == "__main__":
    print(f"设备: {DEVICE}")
    print(f"训练轮数: {EPOCHS}, 批次大小: {BATCH_SIZE}, 学习率: {LR}\n")

    train_dataset = TomatoLeafDataset(os.path.join(DATA_ROOT, "train"), augment=True)
    val_dir = os.path.join(DATA_ROOT, "val")
    if not os.path.isdir(val_dir):
        val_dir = os.path.join(DATA_ROOT, "test")
    val_dataset = TomatoLeafDataset(val_dir, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"训练集: {len(train_dataset)} 张, 验证集: {len(val_dataset)} 张\n")

    models_config = [
        ("Base", False, False),
        ("+SP", True, False),
        ("+CA", False, True),
        ("Full", True, True),
    ]

    results = {}
    for name, use_sp, use_ca in models_config:
        model = FinalModel(num_classes=4, use_sp=use_sp, use_ca=use_ca, pretrained=True)
        results[name] = train_model(model, train_loader, val_loader, name)

    print("\n" + "=" * 50)
    print("训练完成！汇总结果:")
    for name, acc in results.items():
        print(f"  {name}: {acc:.2f}%")
    print("=" * 50)
