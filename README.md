# Chest X-ray Pneumonia Detection using PyTorch and GradCAM
---
# Project Overview (Non Medical -> Educational project)
---
This project is a deep learning-based pneumonia detection system from chest X-ray images.
It uses a pretrained DenseNet-based model to classify images into Normal or Pneumonia, and includes GradCAM visualizations to show which areas of the lungs the model focused on for its prediction.

⚠️ Note: This project is for educational purposes only and is not a substitute for medical diagnosis.
---

---

# Key Features

Binary classification: Normal vs Pneumonia

GradCAM visualizations for explainable AI

Optimized for CPU inference in Colab
---
---
# High evaluation metrics:

Accuracy: 89.38%

Precision: 91.59%

Recall: 94.16%

F1 Score: 92.86%

Simple Gradio web interface for interactive testing

Production-ready inference pipeline

```
---
---
!pip install requirements.txt
```
---
---
```
!git clone https://github.com/<your-username>/chest-xray-pneumonia.git
%cd chest-xray-pneumonia
```
---
# Run Gradio
```
    demo.launch(share=True)
```
---
# How It Works

Image Preprocessing: Resize → Normalize → Tensor

Model Inference: DenseNet-based model predicts probabilities

Prediction: torch.argmax() selects Normal or Pneumonia

GradCAM: Highlights the regions of interest in the lungs

Output: Returns GradCAM visualization + probabilities + text label
----

----
# Evaluation Matrix
    | Metric    | Value  |
    | --------- | ------ |
    | Accuracy  | 89.38% |
    | Precision | 91.59% |
    | Recall    | 94.16% |
    | F1 Score  | 92.86% |

---
# Confusion Matrix

[[119 37]
 [ 25 403]]

Shows strong performance in detecting Pneumonia

High recall ensures minimal false negatives
# Project Structure
---
    chest-xray-pneumonia/
    ├── chest_xray(1).pth       # Pretrained model
    ├── architecture.ipynb          # Colab notebook
    ├── README.md
    ├── requirements.txt        # Python dependencies
    └── ui.py          # gradio X-rays
    └── explain.py         # GradCAM visualization
----
---
# Usage Tips

Always ensure uploaded images are chest X-rays (PNG / JPG)

Borderline cases may have probabilities close to 50/50
---
---
# Example:
Normal probability: 0.61
Pneumonia probability: 0.39
