# CIFAR-10 Improved CNN Model Card

## Model
Improved Convolutional Neural Network for CIFAR-10.

## Dataset
CIFAR-10: 10 classes of 32x32 colour images.

## Preprocessing
Random crop and horizontal flip during training.
Channel normalization for training and testing images.

## Architecture
Convolution, Batch Normalization, ReLU and Max Pooling blocks,
followed by adaptive average pooling and a fully connected classifier.

## Optimizer
AdamW with a cosine learning-rate schedule.

## Evaluation
Training and test accuracy and loss.

## Limitations
Results depend on hardware, random seed, training duration and settings.
The reported test accuracy must be measured by running the program.
