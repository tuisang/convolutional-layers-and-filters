import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import convolve

# =========================
# Load random grayscale image
# =========================
image = np.random.rand(10, 10)
print("Original Image:\n", image)

# =========================
# Define convolution kernels (filters)
# =========================
edge_detection_kernel = np.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
])

blur_kernel = np.ones((3, 3)) / 9

# =========================
# Apply convolution
# =========================
edge_detected_image = convolve(image, edge_detection_kernel)
blurred_image = convolve(image, blur_kernel)

# Normalize edge-detected image for visualization
edge_detected_image = (edge_detected_image - edge_detected_image.min()) / \
                      (edge_detected_image.max() - edge_detected_image.min())

# =========================
# Visualize Original and Filtered Images
# =========================
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original Image")

axes[1].imshow(edge_detected_image, cmap="gray")
axes[1].set_title("Edge Detected")

axes[2].imshow(blurred_image, cmap="gray")
axes[2].set_title("Blurred")

for ax in axes:
    ax.axis("off")  # remove axis for clean display

plt.tight_layout()
plt.show()

# =========================
# TensorFlow Convolution
# =========================
import tensorflow as tf

image_tensor_tf = tf.random.normal([1, 10, 10, 1])

conv_layer_tf = tf.keras.layers.Conv2D(
    filters=1,
    kernel_size=(3, 3),
    strides=(1, 1),
    padding='same'
)

output_tensor_tf = conv_layer_tf(image_tensor_tf)

print(f"TensorFlow Input Shape: {image_tensor_tf.shape}")
print(f"TensorFlow Output Shape: {output_tensor_tf.shape}")

# =========================
# PyTorch Convolution
# =========================
import torch
import torch.nn as nn

image_tensor_pt = torch.randn(1, 1, 10, 10)

conv_layer_pt = nn.Conv2d(
    in_channels=1,
    out_channels=1,
    kernel_size=3,
    stride=1,
    padding=1
)

output_tensor_pt = conv_layer_pt(image_tensor_pt)

print(f"PyTorch Input Shape: {image_tensor_pt.shape}")
print(f"PyTorch Output Shape: {output_tensor_pt.shape}")