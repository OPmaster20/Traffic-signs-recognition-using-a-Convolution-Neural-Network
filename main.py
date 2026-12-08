import kagglehub
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import dmg
import predictor
from model.ResNet18 import ResNet, BasicBlock
from labels import class_labels as cls
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
import os
import pandas as pd
from PIL import Image
from dmg.ShowImage import DI


from collections import Counter
import numpy as np


# download dataset
def download():
    # Download local path
    output_path = './gtsrb'
    # Download latest version
    path = kagglehub.dataset_download("meowmeowmeowmeowmeow/gtsrb-german-traffic-sign",
                                      output_dir=output_path)
    print("Path to dataset files:", path)


# train model
def train():
    # Cuda loading (training on the GPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # training times
    epochs = 20
    # Image Preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        # Mild rotation, translation, scaling, and slight shear (to alleviate the difference between position memory and ROI border)
        transforms.RandomAffine(
            degrees=15,
            translate=(0.08, 0.08),
            scale=(0.9, 1.1),
            shear=5
        ),
        # Lighting and contrast disturbances (note that the hue remains minimal, without disrupting the red/blue color indicators)
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.2,
            hue=0.03
        ),
        # There is a 20% chance of mild blurring, with simulated motion and low-resolution snapshots.
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))
        ], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
        # 20% probability of random small-block occlusion regularization (must be applied after ToTensor + Normalize)
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.08), ratio=(0.3, 3.3))
    ])
    # train dataset
    train_dataset = datasets.ImageFolder(root="gtsrb/Train", transform=transform)

    # output some information about train set
    print("number of classes:", len(train_dataset.classes))
    print("classes label:", train_dataset.classes)
    print("class_to_idx:", train_dataset.class_to_idx)

    targets = np.array(train_dataset.targets)
    num_classes = len(train_dataset.classes)
    counts = np.bincount(targets, minlength=num_classes)

    '''
    # Weighted Cross-Entropy: N / (K * N_c)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=targets
    )
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    print("Class weights (min/max):", weights.min(), weights.max())
    '''

    class_sample_weights = 1.0 / np.maximum(counts, 1)
    sample_weights = torch.as_tensor(class_sample_weights[targets], dtype=torch.double)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(targets),
        replacement=True
    )
    print("Sample weights (min/max):", sample_weights.min().item(), sample_weights.max().item())

    # mini batch loading - each time divided into 64 and randomly shuffle
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False, sampler=sampler, num_workers=8,pin_memory=True)
    #weights = class_weights.cpu().numpy()
    #dmg.plot_imbalance(counts, weights, class_names=train_dataset.classes)


    # Resnet 18
    model = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=43)
    model = model.to(device)

    # loss function
    criterion = nn.CrossEntropyLoss()
    # update parameters
    # Adam(model.parameters(), lr=3e-4)
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    # Mixed precision training: Initialize GradScaler
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # record loss
    epoch_losses = []
    epoch_accs = []

    model.train()

    # mini batch
    for epoch in range(epochs):
        running_loss = 0.0

        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            # Mixed-precision training: Forward propagation + loss calculation are completed in autocast
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            # Mixed-precision training: Backpropagation and optimizer updates are driven by the scaler.
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        avg_loss = running_loss / len(train_loader)
        acc = 100 * correct / total

        epoch_losses.append(avg_loss)
        epoch_accs.append(acc)

        print(f"Epoch {epoch + 1}/{epochs}, Loss={avg_loss:.4f}, Acc={acc:.2f}%")

    print(f"Final Train Acc={acc:.2f}%")
    dmg.plot_metrics(epoch_losses, epoch_accs)

    torch.save({
        "model_state_dict": model.state_dict(),
        "class_labels": cls,
        "num_classes": 43,
        "input_size": 224,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    }, "gtsrb_resnet18.pth")
    print("Model saved to gtsrb_resnet18.pth")


if __name__ == "__main__":
    # dmg.img_dataset()
    # DI().show_random_images()
    train()
    # download()