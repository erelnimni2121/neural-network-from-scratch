import numpy as np

def softmax(W,X):
    # Computes the numerically stable softmax probabilities P
    # X: (n+1, m)
    # W: (n+1, l)
    # Returns P: (m, l)
    
    Z = X.T @ W
    # Finds the maximum value in the matrix - for scaling - prevents overflow
    # axis=1: Tells NumPy to search for the maximum along the columns for each row separately (i.e., the maximum for each sample)
    # keepdims=True: Preserves the two-dimensional nature of the result, allowing us to subtract eta from Z in the next line without a dimension error
    max_row_val_vec = np.max(Z,axis=1,keepdims=True)  

    exp_Z = np.exp(Z - max_row_val_vec) # Applies e^x to each element in the matrix individually (element-wise). Broadcating happens
    P = exp_Z / np.sum(exp_Z, axis=1, keepdims=True) # Sums the elements in each row (axis=1) and returns a column matrix (m, 1). Broadcating happens.
    return P

def softmax_loss(W,X,C):
    # Computes the cross-entropy loss using the log-softmax trick to avoid log(0)
    # X: (n+1, m)
    # C: (m, l)
    # W: (n+1, l)
    # Returns scalar loss F(W).
    
    # Dimensions check
    assert X.shape[1] == C.shape[0]
    assert X.shape[0] == W.shape[0]
    assert C.shape[1] == W.shape[1]

    m = X.shape[1] # The number of columns from the tuple returned by .shape
    Z = X.T @ W  # (m, l) - The maximum in each row will be 0
    max_row_val_vec = np.max(Z, axis=1, keepdims=True)
    Z_shifted = Z - max_row_val_vec 
    
    # Applying a logarithm to the loss function discussed in class—the exponent and the logarithm in the numerator cancel each other out
    log_P = Z_shifted - np.log(np.sum(np.exp(Z_shifted), axis=1, keepdims=True)) 
    
    # Changes the sign to positive (with '-'), and divides by the number of samples m to obtain the average
    # Without an `axis` parameter, sum all the elements in the matrix into a single scalar (a single number)
    loss = -np.sum(C * log_P) / m 
    return loss

def softmax_grad(W,X,C):
    # Computes the gradient of the softmax cross-entropy loss with respect to W
    # Returns grad: (n+1, l)

    # Verify W is a single 2D NumPy matrix (not a list of parameters passed from optimizer)
    if not isinstance(W, np.ndarray) or W.ndim != 2:
        raise TypeError("W must be a single 2D NumPy array, not a list or higher-dimensional tensor.")
    
    # Dimensions check 
    assert X.shape[1] == C.shape[0]
    assert X.shape[0] == W.shape[0]
    assert C.shape[1] == W.shape[1]

    m = X.shape[1]
    P = softmax(W,X)  # (m, l)
    # Cross-entropy gradient from the course derivation: X(P - C) / m.
    # Matrix multiplication between X (n+1, m) and the difference (m, l), which yields a matrix with dimensions (n+1, l) — like W
    grad = (X @ (P - C)) / m 
    return grad


def predict(W,X):
    # Returns predicted class indices (0 to l-1) for each sample in X
    # np.argmax(P, axis=1) returns the index of the maximum value in a row rather than the value itself, in order to return the class number that we are predicting
    P = softmax(W,X) # Calculates the probabilities for each sample and each class (m, l)
    return np.argmax(P, axis=1)