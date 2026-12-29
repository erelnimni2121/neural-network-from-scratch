# Neural Network from Scratch (work in progress)

A NumPy-based machine learning project implementing the mathematical foundations of neural network training without a deep learning framework.

## Current implementation

- Numerically stable softmax classification and cross-entropy loss.
- Analytical gradients and directional gradient verification.
- A reusable mini-batch optimizer implementing SGD, momentum and Adam.
- A synthetic least-squares convergence experiment.
- Softmax training experiments across learning rates and batch sizes, with training/validation metrics and plots.

The current snapshot implements the softmax baseline and optimizer framework; a multilayer neural network and backpropagation are not yet part of this snapshot.

## Run

Use Python 3 with NumPy, SciPy and Matplotlib. The requirements file records versions found in the original project environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m examples.smoke_check
python test_ls_optimizer.py
```

The smoke check is a synthetic verification of softmax and the three optimizers. The least-squares experiment also generates its own data. The original training and gradient-test scripts require the external datasets described in `data/README.md`.

```bash
python gradient_test.py
python train_softmax.py
```

## Structure

- `softmax.py`: stable probabilities, loss, gradient and predictions.
- `optimizer.py`: reusable stochastic optimization framework.
- `data_loader.py`: MATLAB data loading and bias augmentation.
- `gradient_test.py`: gradient test and convergence plots.
- `train_softmax.py`: hyperparameter experiments.
- `test_ls_optimizer.py`: convergence experiment on synthetic least-squares data.
- `results/`: saved experiment plots.

![Least-squares convergence](results/least_squares_convergence.png)

The virtual environment, caches and source dataset files are intentionally excluded. See the dataset documentation for the required input format.
