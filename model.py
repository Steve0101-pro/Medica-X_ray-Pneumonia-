import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models

from torch.cuda.amp import GradScaler, autocast

class chest_xray(nn.Module):
  def __init__(self, pretrained=True):
      super().__init__()

      self.model=models.densenet121(weights="IMAGENET1K_V1" if pretrained else None)
      num_features=self.model.classifier.in_features
      self.model.classifier=nn.Sequential(
          nn.Dropout(0.4),
          nn.Linear(num_features,2)
      )

  def forward(self,x):
        x=self.model(x)
        return x
