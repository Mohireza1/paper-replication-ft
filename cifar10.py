import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms


class Dataset:
    def __init__(self):
        # CIFAR-10 normalization with standard mean/std
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010]
                ),
            ]
        )
        self.data = torchvision.datasets.CIFAR10(
            "./data", train=False, transform=self.transform, download=False
        )
        self.dataloader = DataLoader(self.data, batch_size=128, shuffle=False)
