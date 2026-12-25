import torch
import torch.nn as nn
import torch.optim as optim

from model import DigitClassifier
from data_loader import get_data_loaders


def train_model(hidden_size=32, learning_rate=0.001,
                epochs=30, batch_size=32):

    # Reproducibility
    torch.manual_seed(42)

    # Load data
    train_loader, val_loader, test_loader = get_data_loaders(
        batch_size
    )

    # Create model
    model = DigitClassifier(hidden_size)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    # Store results
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    # Training loop
    for epoch in range(epochs):

        model.train()

        train_loss = 0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            train_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            train_correct += (
                predictions == labels
            ).sum().item()

            train_total += labels.size(0)

        train_loss = train_loss / train_total

        train_accuracy = 100 * train_correct / train_total

        # Validation
        model.eval()

        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)

                predictions = outputs.argmax(dim=1)

                val_correct += (
                    predictions == labels
                ).sum().item()

                val_total += labels.size(0)

        val_loss = val_loss / val_total

        val_accuracy = 100 * val_correct / val_total

        # Save history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        # Display results
        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2f}% | "
            f"Val Acc: {val_accuracy:.2f}%"
        )

    return model, history


if __name__ == "__main__":

    model, history = train_model()

    print("\nTraining Completed Successfully!")

    print(
        f"Final Training Accuracy: "
        f"{history['train_accuracy'][-1]:.2f}%"
    )

    print(
        f"Final Validation Accuracy: "
        f"{history['val_accuracy'][-1]:.2f}%"
    )

    torch.save(model.state_dict(), "baseline_model.pth")

    print("Baseline model saved successfully!")