import torch
import torch.nn as nn

class CIFAR10CNN2(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),

            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),

            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),

            nn.Conv2d(32, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),

            nn.Conv2d(64, 64, 3, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04)
        )


        self.block3 = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1, groups=64, bias=False), # Depthwise Convolution
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),

            nn.Conv2d(64, 128, 1, bias=False), # Pointwise Convolution
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),

            nn.Conv2d(128, 128, 3, 2, 1, dilation=2, groups=128, bias=False), # Depthwise Convolution + Dilated Convolution
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),

            nn.Conv2d(128, 128, 1, bias=False), # Pointwise Convolution
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.05)
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(128, 128, 3, 1, 1, groups=128, bias=False), # Depthwise Convolution
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),

            nn.Conv2d(128, 256, 1, bias=False), # Pointwise Convolution
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),

            nn.Conv2d(256, 32, 1, bias=False),#1X1 convolution to reduce channels
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),

            nn.Conv2d(32, 32, 3, 1, 1, bias=False),#3X3 convolution
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),

            nn.Conv2d(32, 512, 1, bias=False),#1X1 convolution to increase channels
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.04),
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
