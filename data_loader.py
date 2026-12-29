import os
import numpy as np
import scipy.io as sio


def load_dataset(name, data_dir="data", add_bias=True):
    # Map short dataset names to their actual .mat file names
    file_map = {
        "GMM": "GMMData.mat",
        "Peaks": "PeaksData.mat",
        "SwissRoll": "SwissRollData.mat",
    }
    
    # Check if the requested dataset name is valid
    if name not in file_map:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(file_map.keys())}")

    # Build the full path to the file and load the MATLAB data
    path = os.path.join(data_dir, file_map[name])
    mat = sio.loadmat(path) # Loads the file into a Python dictionary named `mat`, which contains the matrices Yt, Ct, Yv, and Cv.

    # Extract train and validation matrices and convert to float64 for high precision
    # Train Set
    X_train = mat["Yt"].astype(np.float64)
    C_train = mat["Ct"].T.astype(np.float64)  # Transpose to shape (samples, classes)
    # Test Set
    X_Test = mat["Yv"].astype(np.float64)
    C_Test = mat["Cv"].T.astype(np.float64)    # Transpose to shape (samples, classes)

    # Add a bottom row of 1s to X so the bias is included in the weight matrix W
    if add_bias:
        ones_train = np.ones((1, X_train.shape[1]), dtype=np.float64) #  X_train.shape[1] = num of columns
        X_train = np.vstack([X_train, ones_train]) # Appends this row of ones below the existing data matrix, such that its dimensions change from (n, m) to (n+1, m).
        
        ones_val = np.ones((1, X_Test.shape[1]), dtype=np.float64)
        X_Test = np.vstack([X_Test, ones_val]) # Appends this row of ones below the existing data matrix, such that its dimensions change from (n, m) to (n+1, m).

    return X_train, C_train, X_Test, C_Test


if __name__ == "__main__":
    # Test loading all three datasets and print their matrix shapes
    for ds in ["GMM", "Peaks", "SwissRoll"]:
        Xt, Ct, Xv, Cv = load_dataset(ds, add_bias=True)
        print(f"{ds}: Xt={Xt.shape}, Ct={Ct.shape} | Xv={Xv.shape}, Cv={Cv.shape}")