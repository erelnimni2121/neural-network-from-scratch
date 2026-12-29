import numpy as np
import matplotlib.pyplot as plt
from optimizer import optimizer  # Import the shared mini-batch optimizer.


def least_squares_loss(w, X, y):
    # X = (n,m)
    # w = (n,1)
    # y = (m,1)
    # Computes F(w) = (1 / 2m) * ||X.T @ w - y||^2
    m = X.shape[1]
    residual = X.T @ w - y
    return np.sum(residual ** 2) / (2 * m)


def least_squares_grad(w, X, y):
    # X = (n,m)
    # w = (n,1)
    # y = (m,1)
    # Computes the gradient of the Least Squares loss: (1 / m) * X @ (X.T @ w - y)
    m = X.shape[1]
    residual = X.T @ w - y
    return (X @ residual) / m


def make_epoch_callback(records, X, y, w_true):
    # Creates a callback that records the loss and distance
    # from the true solution at the end of each epoch
    return lambda epoch, w: records.append((
        epoch + 1,
        least_squares_loss(w, X, y),
        np.linalg.norm(w - w_true)
    ))


def plot_results(results):
    # Display the loss and distance from the true weights side-by-side in one figure
    methods = ("sgd", "momentum", "adam")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left subplot: Loss convergence
    for method in methods:
        history = np.array(results[method]["history"])
        # Clamp to 1e-16 so lines remain visible if exact 0.0 is reached in float64
        axes[0].semilogy(
            history[:, 0],
            np.maximum(history[:, 1], 1e-16),
            label=method.upper()
        )

    axes[0].set_title("Least Squares - Loss Convergence")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (log scale)")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.6)
    axes[0].legend()

    # Right subplot: Distance from true weights
    for method in methods:
        history = np.array(results[method]["history"])
        axes[1].semilogy(
            history[:, 0],
            np.maximum(history[:, 2], 1e-16),
            label=method.upper()
        )

    axes[1].set_title("Least Squares - Distance from True Weights")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Weight Error (log scale)")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("least_squares_convergence.png", dpi=200)
    plt.show()


def run_experiment():
    # X = (n,m)
    # w = (n,1)
    # y = (m,1)
    # Generate a synthetic linear system with a known solution
    rng = np.random.default_rng(3)

    n = 5
    m = 500

    X = rng.standard_normal((n, m))

    # Ensure the system has a unique solution
    if np.linalg.matrix_rank(X) != n:
        raise ValueError("X must have full row rank.")

    w_true = rng.standard_normal(n)
    y = X.T @ w_true

    # Generate the same initial weights for all methods
    w0 = rng.standard_normal(n)

    # 2. Configure the optimization methods
    learning_rates = {
        "sgd": 0.05,
        "momentum": 0.01,
        "adam": 0.03
    }

    results = {}

    # 3. Run each method independently
    for method, lr in learning_rates.items():
        # Record the initial state (epoch 0)
        records = [(
            0,
            least_squares_loss(w0, X, y),
            np.linalg.norm(w0 - w_true)
        )]

        callback = make_epoch_callback(records, X, y, w_true)

        w_final = optimizer(
            grad_fn=least_squares_grad,
            params=w0,
            X=X,
            Y=y,
            lr=lr,
            batch_size=32,
            epochs=80,
            method=method,
            epoch_callback=callback,
            seed=2
        )

        results[method] = {
            "weights": w_final,
            "history": records
        }

        final_loss = least_squares_loss(w_final, X, y)
        weight_error = np.linalg.norm(w_final - w_true)

        print(f"\n--- {method.upper()} ---")
        print(f"Learning rate: {lr}")
        print(f"Final loss: {final_loss:.6e}")
        print(f"Weight error: {weight_error:.6e}")

    # 4. Present the results
    plot_results(results)


if __name__ == "__main__":
    run_experiment()