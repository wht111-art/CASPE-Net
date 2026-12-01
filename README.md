# Tomato Leaf Disease Recognition System
CASPE-Net: A Tomato Leaf Disease Recognition Method Fusing Coordinate Attention and Strip Pooling
# Project Overview 
The project aims to construct an efficient Tomato Leaf Disease recognition model using deep learning techniques. By utilizing an improved EfficientNet-B0 network architecture combined with attention mechanisms (strip pooling module and coordinate attention mechanism), it achieves automatic recognition of common Tomato Leaf Disease features, providing a high-precision and lightweight solution for real-time monitoring and classification of tomato leaf diseases.
# Project Structure
```
CASPE-Net/
├── best_Full.pth                 # weight file
├── train.py                      # Main script for model training
├── model.py                      # Definition of the improved EfficientNet-B0 model
├── coord_att.py                  # Implementation of the Coordinate Attention module
├── strip_pooling.py              # Implementation of the Strip Pooling module
├── predict.py                    # Model prediction script
└── dataset/
    ├── train/                 # Training set
    ├── val/                   # Validation set
    └── test/                  # Test set
```
# Core Technologies 
__1.Improved EfficientNet-B0__：Load ImageNet-pretrained EfficientNet-B0 features and build a lightweight classifier: AdaptiveAvgPool2d, Flatten, Dropout(0.5), Linear(1280, 256), ReLU, Dropout(0.3), Linear(256, 4).  
__2.Integrate Attention Mechanisms：__
  strip pooling module and coordinate attention mechanism, inserted between the backbone features and the classifier  
  __3.The best-checkpoint mechanism__: Save the model only when validation accuracy improves, keeping best_Full.pth and caspe_net.pth
# Recommended Environment
Python 3.12  
PyTorch == 2.12.0 (CUDA 12.8)  
torchvision, Pillow, numpy, tqdm
# Dataset acquisition and structure
The dataset should be organized in the following structure:
```
dataset/
├── train/
│   ├── Grey spot/
│   ├── healthy/
│   ├── Macular/
│   └── mosaic/
├── val/
│   ├── Grey spot/
│   ├── healthy/
│   ├── Macular/
│   └── mosaic/
├── test/
│   ├── Grey spot/
│   ├── healthy/
│   ├── Macular/
│   └── mosaic/
```
Each category folder contains tomato leaf images corresponding to that category, and the folder names must match `CLASS_NAMES` in `train.py` and `predict.py`.
# Model Training 
Use the `train.py` script for model training，after changing the path:
```
python train.py
```
The script trains four configurations (Base, +SP, +CA and Full) and saves the best checkpoint for each.
# Training Parameter Description
During the training process, model weights will be automatically saved. After training, the model performance will be evaluated on the test set.
| Initial learning rate | Epoch| Batch size | 
|1e-3 | 100  | 32   |
Optimizer: AdamW; loss function: CrossEntropyLoss; input image size: 128×128; normalization: mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225].
# Performance Evaluation
After the training is completed, the model will be evaluated on the test set, and key metrics such as accuracy will be output. The full model with Strip Pooling and CoordAtt reaches 94.33% accuracy on the self-built test set. For single-image prediction:
```
python predict.py path/to/image.jpg
```
# References and contact information
The paper is in the submission stage and will update the BiBTeX citation format after its official publication. Currently, it can be temporarily cited:
```
@article{caspe_net_tomato_leaf_disease,  
  title={CASPE-Net: A Tomato Leaf Disease Recognition Method Fusing Coordinate Attention and Strip Pooling},  
  author={[Author's name, to be added when published]},  
  journal={[Journal name, to be supplemented after acceptance]},  
  year={2026},  
  note={Manuscript submitted for publication}  
}
```
# Contact Information
If you encounter code running issues or academic exchange needs, please contact:  
Email:wanghuiting@huuc.edu.cn  
GitHub Issue：Submit an issue directly in this warehouse
