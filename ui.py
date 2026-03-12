import gradio as gr
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from model import ChestXRayModel
from io import BytesIO

from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# -----------------------------
# DEVICE (CPU optimized)
# -----------------------------
device = torch.device("cpu")
torch.set_num_threads(4)


# -----------------------------
# LOAD MODEL
# -----------------------------
model = ChestXRayModel(pretrained=True)

model.load_state_dict(
    torch.load("chest_xray(1).pth", map_location=device)
)

model.to(device)
model.eval()


# -----------------------------
# IMAGE TRANSFORMS
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# inverse normalization for visualization
inv_normalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)


# -----------------------------
# TARGET LAYER FOR GRADCAM
# -----------------------------
target_layers = [model.model.features.denseblock4]


# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict_xray(img):

    if img is None:
        return None, None, "No image uploaded"

    # preprocess image
    img_tensor = transform(img).unsqueeze(0).to(device)

    # -----------------------------
    # FAST INFERENCE
    # -----------------------------
    with torch.inference_mode():
        outputs = model(img_tensor)

    probabilities = torch.softmax(outputs, dim=1)[0]
    print("Probabilities:", probabilities)
    prob_pneumonia = probabilities[0,1].item()
  
    predicted_class = torch.argmax(outputs, dim=1).item()

    label_text = f"""
Prediction: {"Pneumonia" if predicted_class == 1 else "Normal"}

Normal probability: {probabilities[0,0].item():.3f}
Pneumonia probability: {probabilities[0,1].item():.3f}
"""


    # -----------------------------
    # GRADCAM (separate from inference)
    # prevents memory leak
    # -----------------------------
    cam = GradCAM(model=model, target_layers=target_layers)

    targets = [ClassifierOutputTarget(predicted_class)]

    grayscale_cam = cam(
        input_tensor=img_tensor,
        targets=targets
    )[0]

    cam = None
    torch.cuda.empty_cache()


    # -----------------------------
    # IMAGE PREPARATION
    # -----------------------------
    img_display = inv_normalize(img_tensor[0].cpu())
    img_display = img_display.permute(1,2,0).numpy()
    img_display = np.clip(img_display,0,1)

    cam_image = show_cam_on_image(
        img_display,
        grayscale_cam,
        use_rgb=True
    )


    # convert to PIL for Gradio
    cam_pil = Image.fromarray(cam_image)


    return cam_pil, {
        "Normal": 1 - prob_pneumonia,
        "Pneumonia": prob_pneumonia
    }, label_text



# -----------------------------
# GRADIO INTERFACE
# -----------------------------
demo = gr.Interface(

    fn=predict_xray,

    inputs=gr.Image(
        type="pil",
        label="Upload Chest X-ray"
    ),

    outputs=[
        gr.Image(label="GradCAM Visualization"),
        gr.Label(num_top_classes=2, label="Probabilities"),
        gr.Textbox(label="Prediction")
    ],

    title="Chest X-ray Pneumonia Detector (Educational Use)",

    description="Upload a chest X-ray image to detect pneumonia and see the model's attention using GradCAM."
)


demo.launch()
