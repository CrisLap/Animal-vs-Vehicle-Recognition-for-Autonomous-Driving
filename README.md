# Animal vs Vehicle Recognition for Autonomous Driving

**VisionTech Solutions – Computer Vision Project**

## Overview

This project develops a convolutional neural network system to classify images as either **animals** or **vehicles**, supporting road safety and autonomous driving applications in urban environments. The model achieves **92% accuracy** on the test set with balanced performance across both classes.

## Dataset

- **Source**: CIFAR-10 dataset
- **Animals**: bird, cat, deer, dog, frog, horse
- **Vehicles**: airplane, automobile, ship, truck
- **Image Size**: 32×32 RGB pixels
- **Classification Type**: Binary classification

## Project Structure

### 1. Data Exploration
- Dataset import and validation
- Dataset preparation (CIFAR-10 → Binary Classification)
- Exploratory Data Analysis (EDA)
- Key insights on visual variability and class distribution

### 2. Model Development

#### Model 1: Baseline CNN
- Simple convolutional architecture with Conv2D and MaxPooling2D layers
- **Issue**: Prone to overfitting (validation loss diverges)

#### Model 2: Deep CNN with Regularization
- Multiple convolutional blocks (32 → 64 filters)
- Batch Normalization for training stability
- Dropout layers (0.1 and 0.5) to prevent overfitting
- L2 regularization (0.01)
- Data augmentation: Random flip, rotation, zoom, translation
- GlobalAveragePooling2D instead of Flatten

#### Model 3: Transfer Learning with MobileNetV2 (Final Model)
- Pre-trained MobileNetV2 feature extractor
- Fine-tuning on frozen layers
- Custom Dense layers for binary classification
- **Best performance**: 92% test accuracy

### 3. Evaluation Metrics

#### Overall Performance
- **Accuracy**: 92%
- **Macro F1-Score**: 0.91
- **Precision & Recall**: Well-balanced for both classes

#### Class-wise Performance
- **Animal Class**: F1-score = 0.93
- **Vehicle Class**: F1-score = 0.89

#### Confusion Matrix Results
- True Positives: 5593 (Animals), 3563 (Vehicles)
- False Positives/Negatives: ~407-437 each (~8-9% error rate)

### 4. Key Technical Features

- **Custom F1Score Metric**: Epoch-level aggregation for balanced evaluation
- **EarlyStopping Callback**: Prevents overfitting by monitoring validation loss (patience=3)
- **Learning Rate Scheduling**: ReduceLROnPlateau for fine-tuning convergence
- **Data Augmentation**: Improves robustness to viewpoint and illumination variations
- **Reproducibility**: Fixed seed (42) for all random operations

## Model Architecture Highlights

### Regularization Techniques
- Batch Normalization
- Dropout (rates: 0.1, 0.5)
- L2 regularization (lambda=0.01)
- Data augmentation

### Why MobileNetV2?
- Efficient for deployment (lower parameters than deep CNNs)
- Strong pre-trained features on ImageNet
- Effective transfer learning for small image sizes
- Real-world autonomous driving compatibility

## Error Analysis

The model struggles with:
- Low-resolution features in small images
- High occlusion and unusual perspectives
- Ambiguous backgrounds
- Structural patterns misinterpreted due to pixelation

**Symmetric error rate**: False Positives ≈ False Negatives, indicating balanced but not perfect discrimination between classes.

## Next Improvement

During the transfer learning with MobileNetV2 could use 
layers.Rescaling(2.0, offset=-1),  # [0, 1] → [-1, 1] 
in order to allign CiFAR-10 input  to imagenet distribution. IN this way we apply the feature learned on a distribution with the same normalization.

## Usage

### Installation
```bash

pip install -r requirements.txt
