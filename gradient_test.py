import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_dataset
from softmax import softmax_loss, softmax_grad


def _plot_gradient_test(num_iters, zero_order_errors, first_order_errors, title, save_path=None):
    # Plot the results on a semi-log scale (y-axis is logarithmic)
    plt.figure(figsize=(8, 5))
    iters = np.arange(num_iters)
    plt.semilogy(iters, zero_order_errors, marker='o', label=r'0th Order: $|F(W + \epsilon D) - F(W)| \sim O(\epsilon)$')
    plt.semilogy(iters, first_order_errors, marker='s', label=r'1st Order: $|F(W + \epsilon D) - F(W) - \epsilon \langle D, \nabla F \rangle| \sim O(\epsilon^2)$')

    plt.title(title)
    plt.xlabel(r"Iteration k ($\epsilon_k = 0.1 \cdot 0.5^k$)")

    plt.ylabel("Error (log scale)")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)
    plt.show()


def run_gradient_test(loss_fn, grad_fn, W_init, num_iters=25, title="Gradient Test", save_path=None, eps0=0.1):
    # Set a random seed so results are reproducible
    np.random.seed(1)

    # Create a random *direction* matrix D with the exact same shape as W
    D = np.random.randn(*W_init.shape)
    # Normalize D so its norm is 1 (step size is purely epsilon)
    D = D / np.linalg.norm(D)

    # Compute the base loss F(W) and analytical gradient G = grad_W F(W) at the starting point
    F0 = loss_fn(W_init)
    G0 = grad_fn(W_init)

    # Compute the directional derivative <D, G0> (sum of element-wise products)
    dir_deriv = np.sum(D * G0)

    epsilons = []
    zero_order_errors = []   # |F(W + eps*D) - F(W)| -> should decrease by factor of 2
    first_order_errors = []  # |F(W + eps*D) - F(W) - eps*<D, G0>| -> should decrease by factor of 4

    print(f"\n--- {title} ---")
    print(f"{'k':<4} | {'epsilon':<12} | {'0th Order Err':<15} | {'1st Order Err':<15} | {'1st Order Ratio':<15}")
    print("-" * 72)

    for k in range(num_iters):
        # Shrink step size by half at each iteration
        eps = eps0 * (0.5 ** k)
        epsilons.append(eps)

        # Evaluate the loss at the perturbed weights: W + eps * D
        F_perturbed = loss_fn(W_init + eps * D)

        # Compute 0th order error (without gradient) and 1st order error (with gradient)
        err_0 = np.abs(F_perturbed - F0)
        err_1 = np.abs(F_perturbed - F0 - eps * dir_deriv)

        zero_order_errors.append(err_0)
        first_order_errors.append(err_1)

        # Calculate the ratio between previous 1st-order error and current one (expect ~4.0)
        if k > 0 and err_1 > 0:
            ratio = first_order_errors[k - 1] / err_1
        else:
            ratio = np.nan

        print(f"{k:<4} | {eps:<12.2e} | {err_0:<15.4e} | {err_1:<15.4e} | {ratio:<15.2f}")

    _plot_gradient_test(num_iters, zero_order_errors, first_order_errors, title, save_path)


if __name__ == "__main__":
    # Load GMM dataset (with bias row already added to X)
    X_train, C_train, _, _ = load_dataset("GMM", add_bias=True)

    # Initialize weight matrix W of shape (n+1, l) with small random values
    np.random.seed(0)
    W = np.random.randn(X_train.shape[0], C_train.shape[1]) * 0.1 # When generating a matrix using `np.random.randn`, the values ​​are drawn from a standard normal distribution (mean 0, standard deviation 1)—meaning they can also be 2 or 3.

    # Wrap loss and grad so they only take W as input
    loss_fn = lambda w: softmax_loss(w, X_train, C_train)
    grad_fn = lambda w: softmax_grad(w, X_train, C_train)

    # Run the gradient test and display the plot
    run_gradient_test(
        loss_fn,
        grad_fn,
        W,
        num_iters=15,
        title="Softmax Gradient Test (GMM Dataset)",
        save_path="softmax_gradient_test.png"
    )