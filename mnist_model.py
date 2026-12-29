import torch
import torch.nn as nn

from mnist_data import get_data_loaders


class MNISTClassifier(nn.Module):

    def __init__(self, hidden_size=128):

        super().__init__()

        self.fc1 = nn.Linear(784, hidden_size)

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(0.2)

        self.fc2 = nn.Linear(hidden_size, 10)


    def forward(self, x):

        x = self.fc1(x)

        x = self.relu(x)

        x = self.dropout(x)

        x = self.fc2(x)

        return x


if __name__ == "__main__":

    model = MNISTClassifier()

    model.eval()

    print("=" * 50)
    print("DIGITSENSE AI - UPGRADED MODEL")
    print("=" * 50)

    print("\nModel Architecture:")
    print(model)

    train_loader, val_loader, test_loader = (
        get_data_loaders()
    )

    images, labels = next(iter(train_loader))

    with torch.no_grad():

        hidden = model.fc1(images)

        activated = model.relu(hidden)

        dropped = model.dropout(activated)

        output = model(images)

    print("\nInput shape:", images.shape)

    print("Hidden layer shape:", hidden.shape)

    print("After ReLU:", activated.shape)

    print("After Dropout:", dropped.shape)

    print("Output shape:", output.shape)

    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "\nTotal trainable parameters:",
        total_params
    )

    print("\nModel created successfully!")
