import torch
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

def GetCorrectPredCount(pPrediction, pLabels):
    return pPrediction.argmax(dim=1).eq(pLabels).sum().item()

def get_misclassified(model, device, test_loader):
    model.eval()
    misclassified_images, misclassified_preds, misclassified_targets = [], [], []
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            preds = output.argmax(dim=1)
            wrong_idx = preds.ne(target).nonzero(as_tuple=True)[0]
            for idx in wrong_idx:
                misclassified_images.append(data[idx].cpu())
                misclassified_preds.append(preds[idx].cpu())
                misclassified_targets.append(target[idx].cpu())
                if len(misclassified_images) >= 100:
                    return misclassified_images, misclassified_preds, misclassified_targets
    return misclassified_images, misclassified_preds, misclassified_targets

def plot_misclassified(images, preds, targets, classes):
    plt.figure(figsize=(20, 20))
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2023, 0.1994, 0.2010])
    for i in range(len(images)):
        plt.subplot(10, 10, i+1)
        img = images[i].permute(1, 2, 0).numpy()
        img = std * img + mean
        img = np.clip(img, 0, 1)
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"P:{classes[preds[i]]}\nT:{classes[targets[i]]}", fontsize=8)
    plt.tight_layout()
    plt.show()
