import numpy as np


def _validate_hyperparameters(method, lr, batch_size, epochs, grad_fn, epoch_callback):
    # Validate the optimizer method name, numeric hyperparameters, and callbacks
    
    # Ensures that the input is a string
    if not isinstance(method, str):
        raise TypeError("method must be a string.")
    method = method.lower() # Converts to lowercase
    # Checks that it is one of the three supported algorithms.
    if method not in ("sgd", "momentum", "adam"):
        raise ValueError(f"Unknown method: '{method}'. Choose 'sgd', 'momentum', or 'adam'.")

    # Ensuring that it is a real, finite, and strictly positive number, While blocking Boolean values ​​(since in Python, `bool` inherits from `int` and `True == 1`)
    if isinstance(lr, (bool, np.bool_)) or not isinstance(lr, (int, float, np.integer, np.floating)):
        raise TypeError("lr (learning rate) must be a number.")
    if not np.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and strictly positive.")

    # Ensures that both are integers (`int` / `np.integer`) greater than or equal to 1 (also excluding boolean values ​​here).
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if isinstance(epochs, (bool, np.bool_)) or not isinstance(epochs, (int, np.integer)) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")

    # Ensures that `grad_fn` is a callable object, and that `epoch_callback` is either `None` or a callable.
    if not callable(grad_fn):
        raise TypeError("grad_fn must be callable.")
    if epoch_callback is not None and not callable(epoch_callback):
        raise TypeError("epoch_callback must be callable or None.")

    return method


def _validate_dataset(X, Y, params, is_single_param):
    """
    Convert X and Y to float64 arrays and verify consistent dimensions:
    - X has shape (features, m_samples) -> samples are columns
    - Y (or C) has shape (m_samples, num_classes) or (m_samples,) -> samples are rows
    """
    # Converts X and Y to double precision
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    # Verifies that X is a 2D matrix (features x m_samples), that Y is a 1D vector or a 2D matrix, that there is at least one sample (m_samples > 0), and that the number of columns in X equals the number of rows in Y
    if X.ndim != 2:
        raise ValueError("X must be a 2D matrix of shape (features, m_samples).")
    if Y.ndim not in (1, 2):
        raise ValueError("Y must be a 1D vector (m_samples,) or 2D matrix (m_samples, num_classes).")

    m_samples = X.shape[1]
    if m_samples == 0:
        raise ValueError("X must contain at least one sample.")

    # Samples in Y are always along axis 0 (rows), whether Y is 1D or 2D
    if Y.shape[0] != m_samples:
        raise ValueError(
            f"Sample count mismatch: X has {m_samples} columns, but Y has {Y.shape[0]} rows."
        )

    # For single-matrix models (like Softmax W of shape (features, num_classes)), verify dimensions
    # In the case of a single weight matrix (such as W in Softmax), it ensures that the number of rows in W equals the number of features in X, and the number of columns in W equals the number of classes in Y
    if is_single_param and isinstance(params, np.ndarray) and params.ndim == 2:
        if params.shape[0] != X.shape[0]:
            raise ValueError(f"W rows ({params.shape[0]}) must match X features ({X.shape[0]}).")
        if Y.ndim == 2 and params.shape[1] != Y.shape[1]:
            raise ValueError(f"W columns ({params.shape[1]}) must match C class columns ({Y.shape[1]}).")

    # Ensures there are no NaN or Inf values ​​in the data before starting the calculation
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        raise ValueError("X and Y must not contain NaN or infinity.")

    return X, Y, m_samples


def _prepare_params(params):
    """Normalize a single array or list of arrays into clean float64 copies."""
    is_single_param = isinstance(params, np.ndarray) # Checks whether the user passed a single matrix or a list of matrices
    raw_params = [params] if is_single_param else list(params)

    if len(raw_params) == 0:
        raise ValueError("params list must not be empty.")

    
    # Wraps the parameters into a unified list (`param_list`), 
    # converts each element to `np.float64`, checks for the absence of `NaN`/`Inf` values, and creates a clean copy (`p_arr.copy()`) 
    # to ensure that optimizer updates performed within the function do not overwrite the user's original initialization array in-place

    param_list = []
    for idx, p in enumerate(raw_params):
        p_arr = np.asarray(p, dtype=np.float64) # The advantage of `np.asarray` over `np.array` is that if `p` is already an `np.ndarray` of type `float64`, it does not create an unnecessary memory allocation (unlike `np.array`, which always performs a copy)
        if not np.all(np.isfinite(p_arr)): # Returns a Boolean array (True/False) with the same dimensions as p_arr, where True indicates a valid, finite number (i.e., not NaN and not inf / -inf)
            raise ValueError(f"Parameter at index {idx} contains NaN or infinity.")
        param_list.append(p_arr.copy())

    return param_list, is_single_param


def optimizer(
    grad_fn,
    params,
    X,
    Y,
    lr=0.001,
    batch_size=32,
    epochs=50,
    method="adam",
    epoch_callback=None,
    seed=2,
):
    """
    Generic, defensive Mini-Batch Optimizer supporting 'sgd', 'momentum', and 'adam'.
    Consistent with X of shape (features, m_samples) and C/Y of shape (m_samples, classes).
    """
    # 1. Validate inputs using helper functions
    is_single_param = isinstance(params, np.ndarray)
    method = _validate_hyperparameters(method, lr, batch_size, epochs, grad_fn, epoch_callback)
    X, Y, m_samples = _validate_dataset(X, Y, params, is_single_param)
    param_list, is_single_param = _prepare_params(params)

    # 2. Fixed standard hyperparameters from course slides (StochOPT.pdf, pp. 11 & 15)
    gamma = 0.9       # Momentum decay factor
    beta1 = 0.9       # Adam first moment decay rate
    beta2 = 0.999     # Adam second moment decay rate
    eps = 1e-8        # Small constant for numerical stability in Adam

    # 3. Initialize memory buffers and reproducible random generator - Initializes the memory buffers M and V as lists of zero matrices (np.zeros_like(p)) with the same dimensions as each parameter in param_list
    M = [np.zeros_like(p) for p in param_list]
    V = [np.zeros_like(p) for p in param_list]
    rng = np.random.default_rng(seed)
    t = 0  # Global mini-batch step counter

    # 4. Main optimization loop
    for epoch in range(epochs):
        # Generate shuffled sample indices without duplicating X or Y
        perm = rng.permutation(m_samples)

        for start in range(0, m_samples, batch_size):
            batch_idx = perm[start : start + batch_size]

            # Slice columns for X (features x batch) and rows for Y/C (batch x classes)
            X_batch = X[:, batch_idx]
            Y_batch = Y[batch_idx]

            current_input = param_list[0] if is_single_param else param_list
            grads = grad_fn(current_input, X_batch, Y_batch)
            grad_list = [grads] if is_single_param else list(grads)

            # Verify that the number of returned gradients matches the number of parameters (len(grad_list) == len(param_list))
            if len(grad_list) != len(param_list):
                raise ValueError("grad_fn returned a different number of gradients than params.")

            t += 1

            for i in range(len(param_list)):
                g = np.asarray(grad_list[i], dtype=np.float64)

                if g.shape != param_list[i].shape:
                    raise ValueError(
                        f"Gradient shape {g.shape} at index {i} does not match parameter shape {param_list[i].shape}."
                    )
                if not np.all(np.isfinite(g)):
                    raise FloatingPointError(f"Gradient at index {i} contains NaN or infinity at epoch {epoch}.")

                # Apply update rule from StochOPT.pdf
                if method == "sgd":
                    param_list[i] -= lr * g

                elif method == "momentum":
                    M[i] = gamma * M[i] + lr * g
                    param_list[i] -= M[i]

                elif method == "adam":
                    M[i] = beta1 * M[i] + (1.0 - beta1) * g
                    V[i] = beta2 * V[i] + (1.0 - beta2) * (g ** 2)
                    m_hat = M[i] / (1.0 - beta1 ** t)
                    v_hat = V[i] / (1.0 - beta2 ** t)
                    param_list[i] -= lr * m_hat / np.sqrt(v_hat + eps)

                if not np.all(np.isfinite(param_list[i])):
                    raise FloatingPointError(
                        f"Optimization diverged (NaN/Inf) at epoch {epoch}. Try a smaller learning rate."
                    )

        if epoch_callback is not None:
            current_out = param_list[0] if is_single_param else param_list
            epoch_callback(epoch, current_out)

    return param_list[0] if is_single_param else param_list