import os
import sys

import numpy as np
import torch
from PIL import Image

from model import FinalModel

# ================= 配置 =================
# 类别名称必须与训练时完全一致
CLASS_NAMES = ["Grey spot", "healthy", "Macular", "mosaic"]
MODEL_PATH = "./caspe_net.pth"  # 训练后保存的完整模型权重
IMG_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else "./sample.jpg"

    if not os.path.isfile(MODEL_PATH):
        print(f"错误: 找不到权重文件 {MODEL_PATH}，请先运行 train.py 或手动放置权重。")
        sys.exit(1)

    model = FinalModel(num_classes=4, use_sp=True, use_ca=True).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE), strict=False)
    model.eval()

    try:
        img = Image.open(img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    except FileNotFoundError:
        print(f"错误: 找不到图片文件 {img_path}，请检查路径是否正确。")
        sys.exit(1)

    tensor = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    input_tensor = ((tensor - mean) / std).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        pred_idx = torch.argmax(probs).item()

    print("\n========== 预测结果 ==========")
    print(f"图片: {img_path}")
    print(f"预测类别: {CLASS_NAMES[pred_idx]}")
    print(f"置信度: {probs[pred_idx].item() * 100:.2f}%")
    print("==============================")
