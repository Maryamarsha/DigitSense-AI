import torch
import torch.nn as nn
from data_loader import get_data_loaders


class DigitClassifier(nn.Module):

    def __init__(self, hidden_size=32):
        super().__init__()

        # Input to hidden layer
        self.fc1 = nn.Linear(64, hidden_size)

        # Activation function
        self.relu = nn.ReLU()

        # Hidden to output layer
        self.fc2 = nn.Linear(hidden_size, 10)

    def forward(self, x):

        x = self.fc1(x)

        x = self.relu(x)

        x = self.fc2(x)

        return x


if __name__ == "__main__":

    # Create model
    model = DigitClassifier()

    print("Model Architecture:")
    print(model)

    # Load one batch
    train_loader, val_loader, test_loader = get_data_loaders()

    images, labels = next(iter(train_loader))

    # Check tensor shapes
    with torch.no_grad():

        hidden = model.fc1(images)
        activated = model.relu(hidden)
        output = model(images)

    print("\nInput shape:", images.shape)
    print("Hidden layer shape:", hidden.shape)
    print("After ReLU:", activated.shape)
    print("Output shape:", output.shape)

    # Count trainable parameters
    total_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nTotal trainable parameters:", total_params)