import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import mlflow.pytorch
import pandas as pd
import matplotlib.pyplot as plt
import time
import os
import copy

from mnist_model import MNISTClassifier
from mnist_data import get_data_loaders


# Create separate folders
os.makedirs("mnist_models", exist_ok=True)
os.makedirs("mnist_results", exist_ok=True)


# MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("DigitSense-MNIST")


# Hyperparameters
learning_rates = [0.001, 0.003, 0.005]

hidden_sizes = [128, 256]

epochs = 30

batch_size = 128

total_runs = 6

total_epochs = epochs * total_runs


# Load dataset
print("Loading MNIST dataset...")

train_loader, val_loader, test_loader = (
    get_data_loaders(batch_size)
)

print("Dataset loaded successfully!")


# Store results
results = []

best_accuracy = -1

best_loss = float("inf")

best_run = None

run_number = 0

completed_epochs = 0

start_time = time.time()


# Convert time into readable format
def format_time(seconds):

    seconds = int(seconds)

    hours = seconds // 3600

    minutes = (seconds % 3600) // 60

    seconds = seconds % 60

    return f"{hours}h {minutes}m {seconds}s"


# Start experiments
for lr in learning_rates:

    for hidden in hidden_sizes:

        run_number += 1

        torch.manual_seed(42)

        print("\n" + "=" * 65)

        print(
            f"EXPERIMENT {run_number}/{total_runs}"
        )

        print("Learning Rate:", lr)

        print("Hidden Neurons:", hidden)

        print("Epochs:", epochs)

        print("=" * 65)

        run_start = time.time()

        with mlflow.start_run(
            run_name=f"MNIST_Run_{run_number}"
        ) as run:

            # Create model
            model = MNISTClassifier(
                hidden_size=hidden
            )

            # Loss function
            criterion = nn.CrossEntropyLoss()

            # Optimizer
            optimizer = optim.Adam(
                model.parameters(),
                lr=lr
            )

            # Log parameters
            mlflow.log_params({

                "dataset": "MNIST",
                "learning_rate": lr,
                "hidden_size": hidden,
                "epochs": epochs,
                "batch_size": batch_size,
                "dropout": 0.2,
                "optimizer": "Adam",
                "loss_function": "CrossEntropyLoss",
                "input_features": 784,
                "random_seed": 42,
                "augmentation": True

            })

            history = {

                "epoch": [],
                "train_loss": [],
                "val_loss": [],
                "train_accuracy": [],
                "val_accuracy": []

            }

            run_best_accuracy = -1

            run_best_loss = float("inf")

            run_best_epoch = 0

            best_weights = None


            # Training loop
            for epoch in range(epochs):

                epoch_start = time.time()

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

                    train_loss += (
                        loss.item() * images.size(0)
                    )

                    predictions = outputs.argmax(
                        dim=1
                    )

                    train_correct += (
                        predictions == labels
                    ).sum().item()

                    train_total += labels.size(0)


                train_loss /= train_total

                train_accuracy = (
                    100 * train_correct / train_total
                )


                # Validation
                model.eval()

                val_loss = 0

                val_correct = 0

                val_total = 0

                with torch.no_grad():

                    for images, labels in val_loader:

                        outputs = model(images)

                        loss = criterion(
                            outputs, labels
                        )

                        val_loss += (
                            loss.item() * images.size(0)
                        )

                        predictions = outputs.argmax(
                            dim=1
                        )

                        val_correct += (
                            predictions == labels
                        ).sum().item()

                        val_total += labels.size(0)


                val_loss /= val_total

                val_accuracy = (
                    100 * val_correct / val_total
                )


                # Save training history
                history["epoch"].append(epoch + 1)

                history["train_loss"].append(
                    train_loss
                )

                history["val_loss"].append(
                    val_loss
                )

                history["train_accuracy"].append(
                    train_accuracy
                )

                history["val_accuracy"].append(
                    val_accuracy
                )


                # Log MLflow metrics
                mlflow.log_metrics({

                    "train_loss": train_loss,

                    "val_loss": val_loss,

                    "train_accuracy": train_accuracy,

                    "val_accuracy": val_accuracy

                }, step=epoch + 1)


                # Save best checkpoint of this run
                if (
                    val_accuracy > run_best_accuracy
                    or (
                        val_accuracy == run_best_accuracy
                        and val_loss < run_best_loss
                    )
                ):

                    run_best_accuracy = val_accuracy

                    run_best_loss = val_loss

                    run_best_epoch = epoch + 1

                    best_weights = copy.deepcopy(
                        model.state_dict()
                    )

                    torch.save({

                        "model_state_dict": best_weights,
                        "hidden_size": hidden,
                        "learning_rate": lr,
                        "epoch": run_best_epoch,
                        "validation_accuracy":
                            run_best_accuracy,
                        "validation_loss":
                            run_best_loss,
                        "run_number": run_number,
                        "run_id": run.info.run_id

                    }, f"mnist_models/run_{run_number}.pth")


                # Calculate remaining time
                completed_epochs += 1

                elapsed = time.time() - start_time

                average_time = (
                    elapsed / completed_epochs
                )

                remaining_time = (
                    total_epochs - completed_epochs
                ) * average_time

                epoch_time = (
                    time.time() - epoch_start
                )

                progress = (
                    completed_epochs
                    / total_epochs
                ) * 100


                # Display progress
                print(
                    f"\nEpoch [{epoch+1}/{epochs}] "
                    f"| Experiment {run_number}/6"
                )

                print(
                    f"Train Accuracy: "
                    f"{train_accuracy:.2f}% | "
                    f"Validation Accuracy: "
                    f"{val_accuracy:.2f}%"
                )

                print(
                    f"Train Loss: {train_loss:.4f} | "
                    f"Validation Loss: {val_loss:.4f}"
                )

                print(
                    f"Epoch Time: "
                    f"{epoch_time:.1f} seconds"
                )

                print(
                    f"Overall Progress: "
                    f"{progress:.2f}%"
                )

                print(
                    f"Estimated Time Remaining: "
                    f"{format_time(remaining_time)}"
                )

                print("-" * 55)


            # Restore best epoch
            model.load_state_dict(best_weights)

            model.eval()


            # Save history CSV
            history_df = pd.DataFrame(history)

            history_path = (
                f"mnist_results/history_run_{run_number}.csv"
            )

            history_df.to_csv(
                history_path,
                index=False
            )

            mlflow.log_artifact(history_path)


            # Create graphs
            plt.figure(figsize=(14, 5))

            plt.subplot(1, 2, 1)

            plt.plot(
                history["epoch"],
                history["train_loss"],
                label="Training Loss",
                color="#7C3AED",
                linewidth=2
            )

            plt.plot(
                history["epoch"],
                history["val_loss"],
                label="Validation Loss",
                color="#14B8A6",
                linewidth=2
            )

            plt.axvline(
                run_best_epoch,
                color="red",
                linestyle="--",
                label="Selected Epoch"
            )

            plt.xlabel("Epoch")

            plt.ylabel("Loss")

            plt.title("Training vs Validation Loss")

            plt.legend()

            plt.grid(alpha=0.3)


            plt.subplot(1, 2, 2)

            plt.plot(
                history["epoch"],
                history["train_accuracy"],
                label="Training Accuracy",
                color="#7C3AED",
                linewidth=2
            )

            plt.plot(
                history["epoch"],
                history["val_accuracy"],
                label="Validation Accuracy",
                color="#14B8A6",
                linewidth=2
            )

            plt.axvline(
                run_best_epoch,
                color="red",
                linestyle="--",
                label="Selected Epoch"
            )

            plt.xlabel("Epoch")

            plt.ylabel("Accuracy (%)")

            plt.title(
                "Training vs Validation Accuracy"
            )

            plt.legend()

            plt.grid(alpha=0.3)

            plt.suptitle(
                f"DigitSense AI - MNIST Experiment "
                f"{run_number}",
                fontsize=16,
                fontweight="bold"
            )

            plt.tight_layout()

            graph_path = (
                f"mnist_results/run_{run_number}.png"
            )

            plt.savefig(graph_path, dpi=180)

            plt.close()

            mlflow.log_artifact(graph_path)


            # Log best model metrics
            mlflow.log_metrics({

                "best_val_accuracy":
                    run_best_accuracy,

                "best_val_loss":
                    run_best_loss,

                "best_epoch":
                    run_best_epoch

            })


            # Log model in MLflow
            print("\nSaving model in MLflow...")

            model_info = mlflow.pytorch.log_model(

                pytorch_model=model,

                name="model",

                input_example=torch.zeros(
                    2, 784,
                    dtype=torch.float32
                ).numpy(),

                serialization_format="pt2"
            )


            # Store experiment results
            run_time = time.time() - run_start

            results.append({

                "Run": run_number,

                "Learning Rate": lr,

                "Hidden Size": hidden,

                "Best Epoch": run_best_epoch,

                "Train Accuracy":
                    history["train_accuracy"][
                        run_best_epoch - 1
                    ],

                "Validation Accuracy":
                    run_best_accuracy,

                "Train Loss":
                    history["train_loss"][
                        run_best_epoch - 1
                    ],

                "Validation Loss":
                    run_best_loss,

                "Training Time": run_time,

                "Run ID": run.info.run_id,

                "Model URI": model_info.model_uri

            })


            # Save results after every run
            results_df = pd.DataFrame(results)

            results_df.to_csv(
                "mnist_results/experiment_results.csv",
                index=False
            )


            # Select overall best model
            if (
                run_best_accuracy > best_accuracy
                or (
                    run_best_accuracy == best_accuracy
                    and run_best_loss < best_loss
                )
            ):

                best_accuracy = run_best_accuracy

                best_loss = run_best_loss

                best_run = run_number

                torch.save({

                    "model_state_dict": best_weights,

                    "hidden_size": hidden,

                    "learning_rate": lr,

                    "epoch": run_best_epoch,

                    "validation_accuracy":
                        best_accuracy,

                    "validation_loss": best_loss,

                    "run_number": run_number,

                    "run_id": run.info.run_id,

                    "model_uri": model_info.model_uri

                }, "mnist_models/best_model.pth")

                history_df.to_csv(
                    "mnist_results/best_history.csv",
                    index=False
                )

            print("\n" + "=" * 60)

            print(
                f"EXPERIMENT {run_number} COMPLETED"
            )

            print(
                f"Best Validation Accuracy: "
                f"{run_best_accuracy:.2f}%"
            )

            print(
                f"Best Epoch: {run_best_epoch}"
            )

            print(
                f"Experiment Time: "
                f"{format_time(run_time)}"
            )

            print("=" * 60)


# Final results
total_time = time.time() - start_time

print("\n" + "=" * 65)

print("ALL SIX MNIST EXPERIMENTS COMPLETED")

print("=" * 65)

print(
    results_df.iloc[:, :8]
    .round(4)
    .to_string(index=False)
)

print("\nBEST MODEL")

print("Best Run:", best_run)

print(
    f"Best Validation Accuracy: "
    f"{best_accuracy:.2f}%"
)

print(
    f"Best Validation Loss: "
    f"{best_loss:.4f}"
)

print(
    f"Total Training Time: "
    f"{format_time(total_time)}"
)

print("\nBest model saved successfully!")

print("All experiments tracked in MLflow!")

print("MNIST training completed successfully!")
