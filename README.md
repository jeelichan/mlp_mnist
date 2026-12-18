# MNIST Classification with a NumPy MLP

An academic deep learning experiment implementing a multilayer perceptron from scratch in NumPy. The implementation makes the forward pass, backpropagation, Adam updates, and regularization explicit.

## Model and experiments

- Input: 28 × 28 grayscale image, flattened to 784 features.
- Hidden layer: 64 units with ReLU.
- Output: 10 classes with softmax.
- Training split: 55,000 training samples, 5,000 validation samples, 10,000 test samples.

Experiments compare a baseline with L1, L2, dropout, early stopping, and L1 combined with dropout.

## Reproduce

```bash
python -m venv .venv
# Activate the environment for your operating system
python -m pip install -r requirements.txt
python mnist_assignment2.py
```

The script downloads MNIST if the dataset is not present locally. The companion notebook is [mnist_assignment2.ipynb](mnist_assignment2.ipynb).

## Recorded results

The committed [metrics](results/metrics.json) contain the following test accuracies from the recorded run.

| Experiment | Test accuracy |
| --- | ---: |
| Baseline | 97.39% |
| L1 | 97.18% |
| L2 | 97.28% |
| Dropout | 97.37% |
| Early stopping | 97.14% |
| L1 + dropout | 97.25% |

![Experiment summary](results/experiment_summary.png)

These are coursework experiment results, not claims of state-of-the-art performance. Results and plots are saved in `results/`.
