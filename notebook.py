import kagglehub
import os

# Download latest version
path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")

print("Path to dataset files:", path)
os.listdir(path)

%%writefile transform .py
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Subset, ConcatDataset,random_split
def get_data_loader(path,batch_size=16):
    data_path=os.path.join(path,"chest_xray")
    train_transform = transforms.Compose([
    transforms.Resize((256,256)),

    transforms.RandomCrop(224),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(10),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.05,0.05),
        scale=(0.95,1.05)
    ),

    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        (0.485,0.456,0.406),
        (0.229,0.224,0.225)
    )
])

    test_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485,0.456,0.406),
        (0.229,0.224,0.225)
    )
])
    full_dataset=ConcatDataset([
        datasets.ImageFolder(os.path.join(data_path,s)) for s in ["train","test"]])
    train_size=int(0.8*len(full_dataset))
    val_size=int(0.1*len(full_dataset))
    test_size=len(full_dataset) - val_size -train_size

    train_ds,val_ds,test_ds=random_split(full_dataset,[train_size,val_size,test_size],
                                              generator=torch.Generator().manual_seed(42))
    class ApplyTransform(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        def __getitem__(self, idx):
            x, y = self.subset[idx]
            return self.transform(x), y
        def __len__(self):
            return len(self.subset)
    train_loader=DataLoader(ApplyTransform(train_ds, transform=train_transform),batch_size=batch_size,shuffle=True, num_workers=2,
        pin_memory=True)
    validate_loader=DataLoader(ApplyTransform(val_ds,transform=test_transform),batch_size=batch_size,shuffle=False, num_workers=2,
        pin_memory=True)
    test_loader=DataLoader(ApplyTransform(test_ds,transform=test_transform),batch_size=batch_size,shuffle=False, num_workers=2,
        pin_memory=True)
    return train_loader,validate_loader,test_loader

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
import torch
from torch.cuda.amp import autocast, GradScaler

def train_epoch(model, loader, loss_fn, optimizer, device, scaler=None):
    """
    Mixed-precision training for one epoch
    """
    model.train()
    running_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)  # CrossEntropyLoss expects LongTensor

        optimizer.zero_grad()

        # Mixed precision
        with autocast():
            outputs = model(images)
            loss = loss_fn(outputs, labels)

        # Scale gradients if using GradScaler
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(loader)
    return epoch_loss


def validate(model, loader, loss_fn, device):
    """
    Validation without gradient computation
    """
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)  # CrossEntropyLoss expects LongTensor

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            running_loss += loss.item()

    epoch_loss = running_loss / len(loader)
    return epoch_loss
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, f1_score

def evaluate(model, loader, device, threshold=0.35):
    model.eval()
    preds = []
    label_list = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)  # [batch, 2]
            prob = torch.softmax(outputs, dim=1)[:, 1]  # probability of class 1

            preds.extend((prob > threshold).long().cpu().numpy())
            label_list.extend(labels.cpu().numpy())

    acc = accuracy_score(label_list, preds)
    prec = precision_score(label_list, preds)
    rec = recall_score(label_list, preds)
    f1 = f1_score(label_list, preds)
    cm = confusion_matrix(label_list, preds)

    return acc, prec, rec, cm, f1

num_epochs=30
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=chest_xray(pretrained=True).to(device)
for param in model.model.features.parameters():
  param.requires_grad=False
optimizer=optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.StepLR(
    optimizer,
    step_size=5,
    gamma=0.1
)
scaler =GradScaler()
class_count=[1341, 3875]
class_weight=torch.tensor([sum(class_count)/s for s in class_count]).to(device)
loss_fn=nn.CrossEntropyLoss(weight=class_weight)

train_loader, val_loader, test_loader = get_data_loader(path,batch_size=16)
for epoch in range(num_epochs):
  train_loss=train_epoch(model, train_loader, loss_fn, optimizer, device,scaler=scaler)
  val_loss=validate(model, val_loader, loss_fn, device)
  scheduler.step()
  print(f"Epoch {epoch+1}/{num_epochs} — Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
# Finally, evaluate on test set
acc, prec, rec, cm, f1 = evaluate(model, test_loader, device)
print(f"Test Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")
print("Confusion Matrix:\n", cm)
torch.save(model.state_dict(),"Chest_Xray.pth")
