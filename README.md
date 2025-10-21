# LeNet CNN Implementation for MNIST Classification

## Overview
This project implements the LeNet convolutional neural network architecture for digit classification on the MNIST dataset.

## Dataset
- **MNIST**: A dataset of 70,000 handwritten digit images (0-9)
- 60,000 training images and 10,000 test images
- Each image is 28x28 pixels in grayscale

## Model Architecture
This implementation uses the LeNet architecture with the following modifications from the original:

- **ReLU activation function** instead of Sigmoid
- **Max Pooling** instead of Average Pooling

### Model Structure:
- Convolutional Layer 1: 1 input channel → 6 output channels, 5x5 kernel
- Max Pooling Layer 1: 2x2 kernel, stride 2
- Convolutional Layer 2: 6 input channels → 16 output channels, 5x5 kernel
- Max Pooling Layer 2: 2x2 kernel, stride 2
- Fully Connected Layer 1: 16*4*4 → 120 neurons
- Fully Connected Layer 2: 120 → 84 neurons
- Output Layer: 84 → 10 neurons (for 10 digit classes)

## Performance
- **Test Accuracy**: 98.9%

## Files
- `model.py`: LeNet model architecture definition
- `train.py`: Training script with data loading, training loop, and evaluation
- `test.ipynb`: Jupyter notebook for testing and experimentation

## Usage
```bash
python train.py
```

## Requirements
- PyTorch
- torchvision
- numpy
- matplotlib (for visualization in notebook)

The model automatically saves the best performing model to the `models/` directory with the accuracy score in the filename.

## Future Enhancements
- [ ] Create a test.py script for model testing and evaluation
- [ ] Visualize training progress with plots
- [ ] Experiment with hyperparameters and analyze performance changes
- [ ] Implement early stopping