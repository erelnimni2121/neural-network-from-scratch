import numpy as np
import matplotlib.pyplot as plt

from data_loader import load_dataset
from softmax import softmax_loss, softmax_grad, predict
from optimizer import optimizer


def classification_accuracy(W, X, C):
    """
    Computes the percentage of correctly classified samples.

    Parameters:
        W (np.ndarray): Weight matrix of shape (n+1, l).
        X (np.ndarray): Data matrix of shape (n+1, m) where columns are samples.
        C (np.ndarray): One-hot label matrix of shape (m, l) where rows are samples.

    Returns:
        float: Classification accuracy in percentages (0.0 to 100.0).
    """
    predicted_labels = predict(W, X)
    true_labels = np.argmax(C, axis=1)
    return float(100.0 * np.mean(predicted_labels == true_labels))


def evaluate_model(W, X, C):
    """
    Evaluates both cross-entropy loss and classification accuracy for given weights W.

    Parameters:
        W (np.ndarray): Weight matrix of shape (n+1, l).
        X (np.ndarray): Data matrix of shape (n+1, m).
        C (np.ndarray): One-hot label matrix of shape (m, l).

    Returns:
        tuple[float, float]: A pair of (loss, accuracy).
    """
    loss = softmax_loss(W, X, C)
    accuracy = classification_accuracy(W, X, C)
    return loss, accuracy


def make_epoch_callback(history, X_train, C_train, X_val, C_val):
    """
    Factory function (Closure) that builds a callback function for optimizer.
    The returned callback is invoked automatically at the end of each epoch.
    """
    def record_metrics(epoch, W):
        train_loss, train_acc = evaluate_model(W, X_train, C_train)
        val_loss, val_acc = evaluate_model(W, X_val, C_val)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

    return lambda epoch, W: record_metrics(epoch + 1, W)


def initialize_history(W_init, X_train, C_train, X_val, C_val):
    """
    Creates the metrics dictionary and records the baseline performance (epoch 0) before training.
    """
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    train_loss, train_acc = evaluate_model(W_init, X_train, C_train)
    val_loss, val_acc = evaluate_model(W_init, X_val, C_val)

    history["epoch"].append(0)
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_accuracy"].append(train_acc)
    history["val_accuracy"].append(val_acc)

    return history


def train_model(
    X_train, C_train, X_val, C_val,
    W_init, learning_rate, batch_size, epochs, method="adam"
):
    """
    Trains the Softmax classifier using optimizer and tracks training/validation metrics.
    """
    history = initialize_history(W_init, X_train, C_train, X_val, C_val)
    callback = make_epoch_callback(history, X_train, C_train, X_val, C_val)

    W_final = optimizer(
        grad_fn=softmax_grad,
        params=W_init,
        X=X_train,
        Y=C_train,
        lr=learning_rate,
        batch_size=batch_size,
        epochs=epochs,
        method=method,
        epoch_callback=callback,
        seed=0
    )

    return W_final, history


def plot_training(history, dataset_name, lr, batch_size):
    """
    Plots and saves a two-panel figure (Loss and Accuracy for Train vs. Validation)
    for the best hyperparameter configuration, including LR and Batch Size in the title.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Main title displaying the winning hyperparameters for the report
    fig.suptitle(
        f"{dataset_name} - Best Softmax Configuration (LR = {lr}, Batch Size = {batch_size})",
        fontsize=13,
        fontweight="bold"
    )

    epochs = history["epoch"]

    # Left subplot: Cross-Entropy Loss over epochs
    axes[0].plot(epochs, history["train_loss"], label="Training Loss")
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss")
    axes[0].set_title("Softmax Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend()

    # Right subplot: Classification Accuracy (%) over epochs
    axes[1].plot(epochs, history["train_accuracy"], label="Training Accuracy")
    axes[1].plot(epochs, history["val_accuracy"], label="Validation Accuracy")
    axes[1].set_title("Classification Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend()

    # Reserve top 6% of the canvas so the suptitle does not overlap subplot titles
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"{dataset_name}_training.png", dpi=200)
    plt.close(fig)


def plot_all_experiments(all_results, dataset_name):
    """
    Plots and saves a comparison of all 9 hyperparameter experiments on one figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    colors = plt.cm.tab10.colors

    for i, (experiment_name, history) in enumerate(all_results.items()):
        epochs = history["epoch"]
        color = colors[i % len(colors)]

        axes[0].plot(
            epochs, history["train_loss"],
            color=color, linestyle="-",
            label=f"{experiment_name} Train"
        )
        axes[0].plot(
            epochs, history["val_loss"],
            color=color, linestyle="--",
            label=f"{experiment_name} Val"
        )

        axes[1].plot(epochs, history["train_accuracy"], color=color, linestyle="-")
        axes[1].plot(epochs, history["val_accuracy"], color=color, linestyle="--")

    axes[0].set_title(f"{dataset_name} - All Experiments: Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")

    axes[1].set_title(f"{dataset_name} - All Experiments: Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)

    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)

    fig.tight_layout(rect=(0, 0.23, 1, 1))
    fig.savefig(f"{dataset_name}_all_experiments.png", dpi=200)
    plt.close(fig)


def run_experiments(dataset_name):
    """
    Loads a dataset, runs a 3x3 grid search over learning rates and batch sizes,
    prints a summary table with all 4 metrics, selects the best configuration, and saves plots.
    """
    X_train, C_train, X_val, C_val = load_dataset(dataset_name, add_bias=True)

    rng = np.random.default_rng(0)
    W_init = rng.standard_normal((X_train.shape[0], C_train.shape[1])) * 0.01

    learning_rates = [0.001, 0.01, 0.05]
    batch_sizes = [32, 64, 128]
    epochs = 60

    all_results = {}
    best_result = None
    best_score = (-np.inf, -np.inf)

    print(f"\n===== {dataset_name} =====")
    print("LR       | Batch | Train Loss | Val Loss   | Train Acc | Val Acc")
    print("-" * 70)

    for lr in learning_rates:
        for batch_size in batch_sizes:
            W_final, history = train_model(
                X_train, C_train, X_val, C_val,
                W_init, lr, batch_size, epochs, method="adam"
            )

            experiment_name = f"LR={lr}, Batch={batch_size}"
            all_results[experiment_name] = history

            train_loss = history["train_loss"][-1]
            val_loss = history["val_loss"][-1]
            train_acc = history["train_accuracy"][-1]
            val_acc = history["val_accuracy"][-1]

            print(
                f"{lr:<8} | {batch_size:<5} | "
                f"{train_loss:<10.6f} | {val_loss:<10.6f} | "
                f"{train_acc:>8.2f}% | {val_acc:>7.2f}%",
                flush=True
            )

            score = (val_acc, -val_loss)
            if score > best_score:
                best_score = score
                best_result = {
                    "weights": W_final,
                    "history": history,
                    "lr": lr,
                    "batch_size": batch_size
                }

    print(f"\nBest configuration for {dataset_name}:")
    print(f"Learning rate: {best_result['lr']}")
    print(f"Batch size: {best_result['batch_size']}")
    print(
        f"Train Loss: {best_result['history']['train_loss'][-1]:.6f} | "
        f"Val Loss: {best_result['history']['val_loss'][-1]:.6f}"
    )
    print(
        f"Train Acc: {best_result['history']['train_accuracy'][-1]:.2f}% | "
        f"Val Acc: {best_score[0]:.2f}%"
    )

    # Pass the winning lr and batch_size so they appear clearly in the saved figure title
    plot_training(
        best_result["history"],
        dataset_name,
        best_result["lr"],
        best_result["batch_size"]
    )
    plot_all_experiments(all_results, dataset_name)

    return best_result


if __name__ == "__main__":
    peaks_result = run_experiments("Peaks")
    gmm_result = run_experiments("GMM")
    swissroll_result = run_experiments("SwissRoll")