import os
import torch
import mlflow
import mlflow.pytorch
import pandas as pd
import matplotlib.pyplot as plt

from train import train_model


# Create output folders
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("DigitSense-AI")

# Hyperparameter combinations
learning_rates = [0.001, 0.005, 0.01]
hidden_sizes = [32, 64]

results = []

best_accuracy = -1
best_loss = float("inf")
best_run = None
best_params = None

run_number = 0


for lr in learning_rates:

    for hidden in hidden_sizes:

        run_number += 1

        print("\n" + "=" * 60)
        print(f"Experiment {run_number}/6")
        print(f"Learning Rate: {lr}")
        print(f"Hidden Size: {hidden}")
        print("=" * 60)

        with mlflow.start_run(
            run_name=f"Run_{run_number}"
        ) as run:

            # Log parameters
            mlflow.log_params({
                "learning_rate": lr,
                "hidden_size": hidden,
                "epochs": 30,
                "batch_size": 32,
                "optimizer": "Adam",
                "loss_function": "CrossEntropyLoss",
                "seed": 42
            })

            # Train model
            model, history = train_model(
                hidden_size=hidden,
                learning_rate=lr,
                epochs=30,
                batch_size=32
            )

            # Log metrics for every epoch
            for epoch in range(30):

                mlflow.log_metrics({
                    "train_loss":
                        history["train_loss"][epoch],

                    "val_loss":
                        history["val_loss"][epoch],

                    "train_accuracy":
                        history["train_accuracy"][epoch],

                    "val_accuracy":
                        history["val_accuracy"][epoch]
                }, step=epoch + 1)

            # Final results
            train_acc = history["train_accuracy"][-1]
            val_acc = history["val_accuracy"][-1]

            train_loss = history["train_loss"][-1]
            val_loss = history["val_loss"][-1]

            # Save training history
            history_df = pd.DataFrame(history)

            history_df.insert(
                0, "epoch", range(1, 31)
            )

            history_path = (
                f"results/history_run_{run_number}.csv"
            )

            history_df.to_csv(
                history_path, index=False
            )

            mlflow.log_artifact(history_path)

            # Create graphs
            epochs = range(1, 31)

            plt.figure(figsize=(12, 5))

            # Loss graph
            plt.subplot(1, 2, 1)

            plt.plot(
                epochs, history["train_loss"],
                label="Training Loss"
            )

            plt.plot(
                epochs, history["val_loss"],
                label="Validation Loss"
            )

            plt.title("Training vs Validation Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()
            plt.grid(alpha=0.3)

            # Accuracy graph
            plt.subplot(1, 2, 2)

            plt.plot(
                epochs, history["train_accuracy"],
                label="Training Accuracy"
            )

            plt.plot(
                epochs, history["val_accuracy"],
                label="Validation Accuracy"
            )

            plt.title("Training vs Validation Accuracy")
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy (%)")
            plt.legend()
            plt.grid(alpha=0.3)

            plt.suptitle(
                f"DigitSense AI - Experiment {run_number}"
            )

            plt.tight_layout()

            graph_path = (
                f"results/run_{run_number}.png"
            )

            plt.savefig(graph_path, dpi=150)
            plt.close()

            mlflow.log_artifact(graph_path)

            # Log trained model
            model.eval()

            model_info = mlflow.pytorch.log_model(
             pytorch_model=model,
             name="model",
             input_example=torch.zeros(
              2, 64, dtype=torch.float32
    ).numpy(),
    serialization_format="pt2"
)
            # Store experiment results
            results.append({
                "Run": run_number,
                "Learning Rate": lr,
                "Hidden Size": hidden,
                "Train Accuracy": train_acc,
                "Validation Accuracy": val_acc,
                "Train Loss": train_loss,
                "Validation Loss": val_loss,
                "Run ID": run.info.run_id,
                "Model URI": model_info.model_uri
            })

            # Select best model
            if (
                val_acc > best_accuracy or
                (val_acc == best_accuracy
                 and val_loss < best_loss)
            ):

                best_accuracy = val_acc
                best_loss = val_loss
                best_run = run_number

                best_params = {
                    "hidden_size": hidden,
                    "learning_rate": lr,
                    "run_id": run.info.run_id,
                    "model_uri": model_info.model_uri
                }

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "hidden_size": hidden,
                    "learning_rate": lr,
                    "validation_accuracy": val_acc,
                    "run_number": run_number,
                    "run_id": run.info.run_id,
                    "model_uri": model_info.model_uri
                }, "models/best_model.pth")

                history_df.to_csv(
                    "results/best_history.csv",
                    index=False
                )

            print(
                f"\nExperiment {run_number} completed!"
            )

            print(
                f"Validation Accuracy: {val_acc:.2f}%"
            )


# Save comparison results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/experiment_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("ALL EXPERIMENTS COMPLETED")
print("=" * 60)

print(results_df.iloc[:, :7].round(4).to_string(index=False))

print("\nBEST MODEL")
print("Best Run:", best_run)

print(
    "Best Learning Rate:",
    best_params["learning_rate"]
)

print(
    "Best Hidden Size:",
    best_params["hidden_size"]
)

print(
    f"Best Validation Accuracy: {best_accuracy:.2f}%"
)

print(
    f"Best Validation Loss: {best_loss:.4f}"
)

print("\nBest model saved successfully!")
print("All experiments tracked in MLflow!")