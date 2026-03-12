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
