import torch
import numpy as np
from torchvision import transforms
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# 1. Target the last convolutional layer (e.g., denseblock4 for DenseNet)
# Assumes model.model is the DenseNet121 instance
torch_layer = [model.model.features.denseblock4]

# Ensure the target layer requires gradients for GradCAM to work
# This is necessary because the features were frozen during training.
# Temporarily enable gradients for the target layer's parameters.
for param in torch_layer[0].parameters():
    param.requires_grad = True

# 2. Corrected Inverse Normalization
# Mean/Std used: (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
inv_normalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)

# 3. Get one batch from test_loader
dataiter = iter(test_loader)
images, labels = next(dataiter)

# Select first image, add batch dim, move to device
img_input_tensor = images[1].unsqueeze(0).to(device)

# Get the model's prediction for this image (GradCAM needs gradients, so do not use torch.no_grad() around this call)
model.eval() # Ensure model is in eval mode
outputs = model(img_input_tensor)
predicted_class = torch.argmax(outputs, dim=1).item() # Get the index of the highest logit

# 4. Create GradCAM instance
cam = GradCAM(model=model, target_layers=torch_layer)

# 5. Generate the CAM for the predicted class
targets = [ClassifierOutputTarget(predicted_class)] # Specify the predicted class as target
grayscale_cam = cam(input_tensor=img_input_tensor, targets=targets)
grayscale_cam = grayscale_cam[0, :] # Shape: [H, W]

# 6. Prepare image for display
# Unnormalize and move to CPU
img_normalized = images[0].cpu()
img_unnormalized = inv_normalize(img_normalized)

# Convert from Torch (C, H, W) to Numpy (H, W, C)
img_display = img_unnormalized.permute(1, 2, 0).numpy()
img_display = np.clip(img_display, 0, 1) # Ensure values are 0-1

# 7. Overlay the CAM
# show_cam_on_image expects RGB 0-1 float, and grayscale_cam [H, W]
cam_image = show_cam_on_image(img_display, grayscale_cam, use_rgb=True)

# 8. Display
plt.figure(figsize=(6, 6))
plt.imshow(cam_image)
plt.title(f"GradCAM Visualization (Predicted Class: {predicted_class})")
plt.axis('off')
plt.show()
