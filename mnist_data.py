import torch
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split


def get_data_loaders(batch_size=128):

    # Training transformations
    train_transform = transforms.Compose([

        transforms.RandomAffine(
            degrees=12,
            translate=(0.08, 0.08),
            scale=(0.90, 1.10)
        ),

        transforms.ToTensor(),

        transforms.Lambda(
            lambda x: x.flatten()
        )
    ])

    # Validation and testing transformations
    test_transform = transforms.Compose([

        transforms.ToTensor(),

        transforms.Lambda(
            lambda x: x.flatten()
        )
    ])

    # Download training dataset
    train_data = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=train_transform
    )

    # Validation dataset without augmentation
    val_data = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=test_transform
    )

    # Download official testing dataset
    test_data = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=test_transform
    )

    # Split training and validation data
    train_indices, val_indices = train_test_split(
        range(len(train_data)),
        test_size=0.10,
        random_state=42,
        stratify=train_data.targets.numpy()
    )

    train_dataset = Subset(
        train_data,
        train_indices
    )

    val_dataset = Subset(
        val_data,
        val_indices
    )

    # Training DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    # Validation DataLoader
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # Testing DataLoader
    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader


# Test dataset
if __name__ == "__main__":

    torch.manual_seed(42)

    print("Loading MNIST Dataset...")

    train_loader, val_loader, test_loader = (
        get_data_loaders()
    )

    print("\n" + "=" * 50)
    print("DIGITSENSE AI - MNIST DATASET")
    print("=" * 50)

    print(
        "Training images:",
        len(train_loader.dataset)
    )

    print(
        "Validation images:",
        len(val_loader.dataset)
    )

    print(
        "Testing images:",
        len(test_loader.dataset)
    )

    total = (
        len(train_loader.dataset)
        + len(val_loader.dataset)
        + len(test_loader.dataset)
    )

    print("Total images:", total)

    print(
        "Training batches:",
        len(train_loader)
    )

    images, labels = next(iter(train_loader))

    print("\nImage shape:", images.shape)
    print("Label shape:", labels.shape)

    print(
        "Minimum pixel value:",
        images.min().item()
    )

    print(
        "Maximum pixel value:",
        images.max().item()
    )

    # Display 20 sample images
    plt.figure(figsize=(12, 7))

    for i in range(20):

        plt.subplot(4, 5, i + 1)

        plt.imshow(
            images[i].reshape(28, 28),
            cmap="gray"
        )

        plt.title(
            f"Digit: {labels[i].item()}",
            fontsize=12
        )

        plt.axis("off")

    plt.suptitle(
        "DigitSense AI - MNIST Training Samples",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        "mnist_samples.png",
        dpi=150
    )

    print("\nDataset loaded successfully!")
    print("Sample images saved successfully!")

    plt.show()
