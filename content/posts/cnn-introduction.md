---
title: "Introduction to Convolutional Neural Networks (CNNs)"
date: 2025-08-04T21:00:00+02:00
draft: false
tags: ["deep learning", "cnn", "machine learning", "neural networks"]
categories: ["Machine Learning", "Deep Learning"]
author: "Emil Jurkowski"
summary: "A practical introduction to Convolutional Neural Networks (CNNs), the backbone of modern computer vision. This post is the first part of a series covering typical CNN layers with insights and examples."
---

Convolutional Neural Networks (CNNs) have revolutionized the field of computer vision and are foundational in applications ranging from image classification and object detection to medical imaging and autonomous vehicles. In this series, we’ll break down CNNs layer by layer, understand their inner workings, and build an intuition for how they learn from visual data.

## What is a CNN?

A CNN is a type of neural network specifically designed to process data with grid-like topology, such as images. Unlike fully connected networks, CNNs take advantage of spatial structure by applying *convolutions* — sliding filters over the input image to extract features.

Here’s a basic diagram of how a CNN processes an image:

![CNN architecture diagram](/images/first-conv-layer.png)

> _Illustration: A simple CNN architecture with convolutional layers, ReLU, pooling, and fully connected layers._

## Why CNNs for Images?

Images are high-dimensional. A 224×224 RGB image has 150K+ values. Connecting all these to a fully connected neural network would be inefficient and would ignore the spatial relationships between pixels. CNNs address this by:

- **Using local filters** (convolutions) to detect patterns like edges, textures, shapes.
- **Sharing parameters** across space to reduce complexity.
- **Downsampling** via pooling layers to focus on the most important features.

## Typical CNN Layers (Upcoming in This Series)

In the upcoming posts, we will cover each of these layers in depth:

1. **Convolutional Layer** – the core building block that performs feature extraction.  
2. **ReLU (Activation)** – introduces non-linearity.  
3. **Pooling Layer** – reduces dimensionality while retaining important features.  
4. **Fully Connected Layer** – combines features for classification.  
5. **Dropout / BatchNorm / Padding** – support layers that improve generalization and training.

Each post will include:  
- Visualizations  
- Mathematical intuition  
- Practical PyTorch examples  
- Tips for model performance

## 🔍 Understanding Convolution: A Simple Mathematical Example

To grasp how convolutional layers work, let’s start with a simple example of applying a filter (kernel) to a one-dimensional input.

Suppose we have an input signal:

$$
x = [1, 2, 3, 4, 5]
$$

and a filter (kernel):

$$
w = [2, 1]
$$

The discrete convolution at position $t$ is defined as:

$$
s(t) = (x * w)(t) = \sum_{\tau} x(\tau) \cdot w(t - \tau)
$$

Calculating this with zero-padding and stride of 1 gives the output $s$:

| Position $t$ | Calculation                  | Result |
|--------------|------------------------------|--------|
| 0            | $1 \times 2 + 0 \times 1$    | 2      |
| 1            | $2 \times 2 + 1 \times 1$    | 5      |
| 2            | $3 \times 2 + 2 \times 1$    | 8      |
| 3            | $4 \times 2 + 3 \times 1$    | 11     |
| 4            | $5 \times 2 + 4 \times 1$    | 14     |

Resulting in:

$$
s = [2, 5, 8, 11, 14]
$$

## Simple Example: A CNN in PyTorch

```python
import torch
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(16 * 16 * 16, 10)  # assuming input 32x32 image

    def forward(self, x):
        x = self.pool(self.relu(self.conv(x)))
        x = x.view(-1, 16 * 16 * 16)
        x = self.fc(x)
        return x

