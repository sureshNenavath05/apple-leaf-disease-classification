# Apple Disease Classification Project - Complete Guide

## 📋 Project Overview

This project implements a deep learning solution for classifying apple leaf diseases using PyTorch and MobileNetV2. The system can identify 6 different conditions: complex, healthy, mildew, rust, scab, and spot.

## 🗂️ Project Structure

```
AppleProject/
├── inspect_dataset.py
├── train_apple_mobile_cpu.py
├── save_model.py
├── predict.py
├── apple_mobilenet_cpu.pth (generated)
└── apple_model_full.pt (generated)
```

## 🚀 Step-by-Step Execution Guide

### **Step 1: Dataset Inspection**

**File:** `inspect_dataset.py`

**Purpose:** Verify dataset structure and ensure proper organization

**Command:**

```bash
python inspect_dataset.py
```

**What it does:**

- Walks through your dataset directory
- Prints folder structure and file names
- Helps confirm data is organized in `train/` and `val/` subdirectories

### **Step 2: Model Training**

**File:** `train_apple_mobile_cpu.py`

**Purpose:** Train the MobileNetV2 model on your apple disease dataset

**Command:**

```bash
python train_apple_mobile_cpu.py --data-root "C:\Users\Rup\Downloads\Apple2021\Apple2021\data" --epochs 10 --batch-size 32 --lr 0.0001
```

**Parameters:**

- `--data-root`: Path to your dataset root directory
- `--epochs`: Number of training iterations (default: 10)
- `--batch-size`: Images processed per batch (default: 32)
- `--lr`: Learning rate (default: 0.0001)

**Training Output Explained:**

- **Epoch Progress:** Shows training progress with accuracy and loss
- **Training Loss/Acc:** Model performance on training data
- **Validation Loss/Acc:** Model performance on unseen validation data
- **Final Model:** Saves as `apple_mobilenet_cpu.pth`

### **Step 3: Model Conversion**

**File:** `save_model.py`

**Purpose:** Convert state dictionary to full model for easier deployment

**Command:**

```bash
python save_model.py
```

**What it does:**

- Loads the trained state dictionary
- Recreates the model architecture
- Saves complete model as `apple_model_full.pt`
- **Note:** There was an import error in your original file that needs fixing

### **Step 4: Prediction**

**File:** `predict.py`

**Purpose:** Use trained model to classify new apple leaf images

**Command:**

```bash
python predict.py --image "path_to_your_image.jpg" --model "apple_model_full.pt"
```

## 🔧 Technical Details

### **Model Architecture: MobileNetV2**

- **Backbone:** Pre-trained on ImageNet
- **Classifier:** Custom linear layer (1280 → 6 classes)
- **Input Size:** 224×224 pixels
- **Output:** 6-class probability distribution

### **Data Preprocessing**

**Training Transformations:**

- Resize to 224×224
- Random horizontal flip
- Random rotation (±10 degrees)
- Convert to tensor

**Validation/Prediction Transformations:**

- Resize to 224×224
- Convert to tensor

### **Training Configuration**

- **Optimizer:** Adam (learning rate: 1e-4)
- **Loss Function:** CrossEntropyLoss
- **Device:** CPU (as specified)
- **Workers:** Automatic CPU core optimization

## 📊 Performance Analysis

Based on your training logs:

**Final Epoch Results:**

- **Training Accuracy:** 97.11% (Excellent)
- **Validation Accuracy:** 93.81% (Very Good)
- **Training Loss:** 0.0840 (Low)
- **Validation Loss:** 0.1987 (Acceptable)

**Observations:**

- Model shows excellent learning capability
- Minimal overfitting (small gap between train/val accuracy)
- Validation accuracy >93% indicates good generalization

## 🛠️ Troubleshooting

### **Common Issues & Solutions:**

1. **Import Error in save_model.py**

   ```python
   # Fix: Remove incorrect import and define create_model locally
   import torch
   import torch.nn as nn
   from torchvision import models

   def create_model():
       model = models.mobilenet_v2(weights=None)
       model.classifier[1] = nn.Linear(1280, 6)
       return model
   ```

2. **Slow Training**

   - Consider reducing batch size
   - Use GPU if available (modify device to "cuda")
   - Reduce image size for faster processing

3. **Low Accuracy**
   - Increase epochs
   - Adjust learning rate
   - Add more data augmentation
   - Check dataset balance

## 📈 Next Steps & Improvements

1. **Model Deployment**

   - Create web interface with Streamlit or Flask
   - Build mobile app using PyTorch Mobile

2. **Performance Enhancement**

   - Experiment with different architectures (ResNet, EfficientNet)
   - Implement learning rate scheduling
   - Add early stopping

3. **Data Enhancement**
   - Collect more diverse images
   - Implement advanced augmentation techniques
   - Address class imbalance if present

## 💡 Key Insights

1. **Training Time:** ~4.6 seconds per iteration (CPU)
2. **Convergence:** Model stabilizes around epoch 6-7
3. **Practical Use:** 93.8% validation accuracy is sufficient for real-world applications
4. **Resource Usage:** CPU-only training is feasible but slower than GPU

## 🎯 Usage Example

```bash
# Complete workflow
python inspect_dataset.py
python train_apple_mobile_cpu.py --data-root "your_data_path" --epochs 10
python save_model.py
python predict.py --image "test_apple_leaf.jpg"
```

This project successfully demonstrates a complete machine learning pipeline from data inspection to deployment-ready prediction system for apple disease classification.

---
