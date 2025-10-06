import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import CIFAR10CNN2
from utils import GetCorrectPredCount, get_misclassified, plot_misclassified
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Mean/std for CIFAR10
mean = (0.4914, 0.4822, 0.4465)
std = (0.2023, 0.1994, 0.2010)

# Data augmentations
train_transforms = A.Compose([
    A.HorizontalFlip(p=0.3),
    A.Affine(translate_percent={'x': (-0.2, 0.2), 'y': (-0.2, 0.2)},
             scale=(0.8, 1.2), rotate=(-20, 20), shear=(-10, 10), p=0.3),
    A.ElasticTransform(alpha=120, sigma=8, p=0.3),
    A.ColorJitter(0.2, 0.2, 0.2, 0.1, p=0.5),
    A.CoarseDropout(num_holes_range=(1,3),
                    hole_height_range=(5,20),
                    hole_width_range=(5,20),
                    fill=(int(mean[0]*255), int(mean[1]*255), int(mean[2]*255)),
                    p=0.3),
    A.Normalize(mean=mean, std=std),
    ToTensorV2()
])

test_transforms = A.Compose([
    A.Normalize(mean=mean, std=std),
    ToTensorV2()
])

# Albumentations-compatible dataset
from torchvision.datasets import CIFAR10
class CIFAR10Albumentations(CIFAR10):
    def __init__(self, root, train=True, transform=None, download=False):
        super().__init__(root=root, train=train, download=download)
        self.albu_transform = transform
    def __getitem__(self, idx):
        img, label = self.data[idx], self.targets[idx]
        if self.albu_transform:
            img = self.albu_transform(image=img)['image']
        return img, label

# Data loaders
train_data = CIFAR10Albumentations(root="./data", train=True, transform=train_transforms, download=True)
test_data = CIFAR10Albumentations(root="./data", train=False, transform=test_transforms, download=True)

batch_size = 200
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

# Model
model = CIFAR10CNN2().to(device)

# Loss, optimizer, scheduler
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=3e-4)
scheduler = OneCycleLR(optimizer, max_lr=0.2, epochs=100, steps_per_epoch=len(train_loader), pct_start=0.15, div_factor=20, final_div_factor=200)

# Train/test loops
train_losses, test_losses, train_acc, test_acc = [], [], [], []

def train(model, device, train_loader, optimizer, criterion, scheduler):
    model.train()
    correct, processed, train_loss = 0, 0, 0
    pbar = tqdm(train_loader)
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        pred = model(data)
        loss = criterion(pred, target)
        train_loss += loss.item()
        loss.backward()
        optimizer.step()
        scheduler.step()
        correct += GetCorrectPredCount(pred, target)
        processed += len(data)
        pbar.set_description(f"Loss={loss.item():.4f} Acc={100*correct/processed:0.2f}")
    train_acc.append(100*correct/processed)
    train_losses.append(train_loss/len(train_loader))

def test(model, device, test_loader, criterion):
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            correct += GetCorrectPredCount(output, target)
    avg_loss = test_loss / len(test_loader)
    acc = 100. * correct / len(test_loader.dataset)
    test_losses.append(avg_loss)
    test_acc.append(acc)
    print(f"Test: Avg Loss={avg_loss:.4f}, Accuracy={acc:.2f}%")
    return avg_loss, acc


if __name__ == "__main__":
    print("Starting Training...")
    for epoch in range(1, 101):
        print(f"Epoch {epoch}")
        train(model, device, train_loader, optimizer, criterion, scheduler)
        test(model, device, test_loader, criterion)
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")

    # Plot metrics
    fig, axs = plt.subplots(2,2,figsize=(15,10))
    axs[0,0].plot(train_losses); axs[0,0].set_title("Train Loss")
    axs[1,0].plot(train_acc); axs[1,0].set_title("Train Accuracy")
    axs[0,1].plot(test_losses); axs[0,1].set_title("Test Loss")
    axs[1,1].plot(test_acc); axs[1,1].set_title("Test Accuracy")
    plt.tight_layout(); plt.show()

    # Misclassified samples
    classes = ('airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck')
    miscl_images, miscl_preds, miscl_targets = get_misclassified(model, device, test_loader)
    plot_misclassified(miscl_images, miscl_preds, miscl_targets, classes)
