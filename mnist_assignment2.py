"""Assignment 2 — MNIST MLP and learning-strategy experiments.

This is a self-contained NumPy implementation of the architecture used in
the course slides:

    Flatten(28 x 28) -> Dense(64, ReLU) -> Dense(10, Softmax)

It follows the slide parameters (Adam, batch size 100, 10 epochs) and adds
the five requested experiments.  The script intentionally keeps the model
implementation explicit so that the forward pass, backpropagation,
regularization, dropout, and early stopping can be inspected without a
TensorFlow installation.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Dict, Iterable, Tuple
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "mnist.npz"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_SUMMARY = {
    "Flatten": {"output_shape": "(None, 784)", "params": 0},
    "Dense (ReLU)": {"output_shape": "(None, 64)", "params": 50240},
    "Dense (Softmax)": {"output_shape": "(None, 10)", "params": 650},
    "Total params": 50890,
}


def load_mnist(path: Path = DATA_PATH) -> Tuple[np.ndarray, ...]:
    """Load the standard Keras MNIST archive and make the slide split."""

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MNIST to {path} ...")
        urlretrieve(MNIST_URL, path)

    with np.load(path) as data:
        x_train = data["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
        y_train = data["y_train"].astype(np.int64)
        x_test = data["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
        y_test = data["y_test"].astype(np.int64)

    # The slides describe 55,000 training, 5,000 validation, and 10,000 test.
    return x_train[:55000], y_train[:55000], x_train[55000:], y_train[55000:], x_test, y_test


def one_hot(labels: np.ndarray, classes: int = 10) -> np.ndarray:
    result = np.zeros((len(labels), classes), dtype=np.float32)
    result[np.arange(len(labels)), labels] = 1.0
    return result


class MLP:
    """A small dense neural network with Adam optimization."""

    def __init__(
        self,
        seed: int = 7,
        l1_rate: float = 0.0,
        l2_rate: float = 0.0,
        dropout_rate: float = 0.0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = (rng.standard_normal((784, 64)).astype(np.float32) * np.sqrt(2 / 784))
        self.b1 = np.zeros(64, dtype=np.float32)
        self.w2 = (rng.standard_normal((64, 10)).astype(np.float32) * np.sqrt(2 / 64))
        self.b2 = np.zeros(10, dtype=np.float32)
        self.l1_rate = l1_rate
        self.l2_rate = l2_rate
        self.dropout_rate = dropout_rate
        self.rng = np.random.default_rng(seed + 1000)
        self.adam_m = {name: np.zeros_like(value) for name, value in self.params().items()}
        self.adam_v = {name: np.zeros_like(value) for name, value in self.params().items()}
        self.adam_step = 0

    def params(self) -> Dict[str, np.ndarray]:
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2}

    def state(self) -> Dict[str, np.ndarray]:
        return {name: value.copy() for name, value in self.params().items()}

    def load_state(self, state: Dict[str, np.ndarray]) -> None:
        for name, value in state.items():
            setattr(self, name, value.copy())

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0.0)

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        shifted = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward(self, x: np.ndarray, training: bool = False):
        z1 = x @ self.w1 + self.b1
        h1 = self._relu(z1)
        dropout_mask = None
        if training and self.dropout_rate > 0.0:
            keep = 1.0 - self.dropout_rate
            dropout_mask = (self.rng.random(h1.shape) < keep).astype(np.float32) / keep
            h1 = h1 * dropout_mask
        probs = self._softmax(h1 @ self.w2 + self.b2)
        return z1, h1, probs, dropout_mask

    def loss(self, x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        _, _, probs, _ = self.forward(x, training=False)
        labels = one_hot(y)
        data_loss = -np.sum(labels * np.log(probs + 1e-8)) / len(x)
        reg_loss = self.l1_rate * (np.abs(self.w1).sum() + np.abs(self.w2).sum())
        reg_loss += 0.5 * self.l2_rate * ((self.w1**2).sum() + (self.w2**2).sum())
        accuracy = float(np.mean(np.argmax(probs, axis=1) == y))
        return float(data_loss + reg_loss), accuracy

    def train_batch(self, x: np.ndarray, y: np.ndarray, learning_rate: float = 1e-3) -> None:
        z1, h1, probs, dropout_mask = self.forward(x, training=True)
        labels = one_hot(y)
        batch_size = len(x)

        dz2 = (probs - labels) / batch_size
        dw2 = h1.T @ dz2
        db2 = dz2.sum(axis=0)
        dh1 = dz2 @ self.w2.T
        if dropout_mask is not None:
            dh1 *= dropout_mask
        dz1 = dh1 * (z1 > 0)
        dw1 = x.T @ dz1
        db1 = dz1.sum(axis=0)

        dw1 += self.l1_rate * np.sign(self.w1) + self.l2_rate * self.w1
        dw2 += self.l1_rate * np.sign(self.w2) + self.l2_rate * self.w2

        grads = {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2}
        self.adam_step += 1
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        for name, grad in grads.items():
            self.adam_m[name] = beta1 * self.adam_m[name] + (1 - beta1) * grad
            self.adam_v[name] = beta2 * self.adam_v[name] + (1 - beta2) * (grad * grad)
            m_hat = self.adam_m[name] / (1 - beta1**self.adam_step)
            v_hat = self.adam_v[name] / (1 - beta2**self.adam_step)
            self.params()[name][...] -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)


def batches(indices: np.ndarray, batch_size: int) -> Iterable[np.ndarray]:
    for start in range(0, len(indices), batch_size):
        yield indices[start : start + batch_size]


def train_scenario(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    name: str,
    seed: int,
    epochs: int = 10,
    batch_size: int = 100,
    l1_rate: float = 0.0,
    l2_rate: float = 0.0,
    dropout_rate: float = 0.0,
    early_stopping: bool = False,
    patience: int = 2,
    min_delta: float = 1e-3,
) -> Dict:
    model = MLP(seed=seed, l1_rate=l1_rate, l2_rate=l2_rate, dropout_rate=dropout_rate)
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    best_state = None
    best_val_loss = float("inf")
    wait = 0
    rng = np.random.default_rng(seed + 2000)

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x_train))
        for batch_idx in batches(order, batch_size):
            model.train_batch(x_train[batch_idx], y_train[batch_idx])

        loss, accuracy = model.loss(x_train, y_train)
        val_loss, val_accuracy = model.loss(x_val, y_val)
        history["loss"].append(loss)
        history["accuracy"].append(accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        print(f"{name:18s} epoch {epoch:02d}: loss={loss:.4f} acc={accuracy:.4f} val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}")

        if early_stopping:
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_state = model.state()
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"{name}: early stopping at epoch {epoch}; restoring best validation weights")
                    if best_state is not None:
                        model.load_state(best_state)
                    break

    test_loss, test_accuracy = model.loss(x_test, y_test)
    result = {
        "name": name,
        "params": {
            "l1_rate": l1_rate,
            "l2_rate": l2_rate,
            "dropout_rate": dropout_rate,
            "early_stopping": early_stopping,
            "patience": patience if early_stopping else None,
            "epochs_requested": epochs,
            "epochs_trained": len(history["loss"]),
            "batch_size": batch_size,
            "optimizer": "Adam",
            "learning_rate": 0.001,
        },
        "history": history,
        "metrics": {
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "best_val_loss": min(history["val_loss"]),
            "best_val_accuracy": max(history["val_accuracy"]),
        },
        "model_summary": MODEL_SUMMARY,
    }
    return result


def plot_history(result: Dict, output_path: Path) -> None:
    history = result["history"]
    epochs = np.arange(1, len(history["loss"]) + 1)
    teal, orange, ink, muted = "#205B5A", "#C8683A", "#101827", "#637083"

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=160)
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#D8D0C3")
        ax.tick_params(colors=muted, labelsize=8)
        ax.grid(axis="y", color="#EEEAE2", linewidth=0.8)
    axes[0].plot(epochs, history["loss"], color=teal, linewidth=2.3, label="train")
    axes[0].plot(epochs, history["val_loss"], color=orange, linewidth=2.3, label="validation")
    axes[0].set_title("Loss", loc="left", color=ink, fontweight="bold")
    axes[0].set_xlabel("Epoch", color=muted)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(epochs, history["accuracy"], color=teal, linewidth=2.3, label="train")
    axes[1].plot(epochs, history["val_accuracy"], color=orange, linewidth=2.3, label="validation")
    axes[1].set_title("Accuracy", loc="left", color=ink, fontweight="bold")
    axes[1].set_xlabel("Epoch", color=muted)
    axes[1].set_ylim(0.8, 1.01)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(result["name"], x=0.07, ha="left", fontsize=14, fontweight="bold", color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_summary(results: Dict[str, Dict], output_path: Path) -> None:
    labels = ["L1", "L2", "Dropout", "Early stop", "L1 + Dropout"]
    keys = ["l1", "l2", "dropout", "early_stopping", "l1_dropout"]
    teal, orange, ink, muted = "#205B5A", "#C8683A", "#101827", "#637083"
    test_acc = [results[k]["metrics"]["test_accuracy"] for k in keys]
    best_val = [results[k]["metrics"]["best_val_accuracy"] for k in keys]

    fig, ax = plt.subplots(figsize=(10.2, 4.2), dpi=160)
    x = np.arange(len(labels))
    width = 0.36
    ax.bar(x - width / 2, best_val, width, label="best validation", color=teal)
    ax.bar(x + width / 2, test_acc, width, label="test", color=orange)
    ax.set_ylim(0.94, 1.005)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Accuracy")
    ax.set_title("Comparison of requested experiments", loc="left", color=ink, fontweight="bold")
    ax.grid(axis="y", color="#EEEAE2", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#D8D0C3")
    ax.tick_params(colors=muted, labelsize=8)
    ax.legend(frameon=False, ncol=2, loc="lower right")
    for i, value in enumerate(test_acc):
        ax.text(i + width / 2, value + 0.0007, f"{value:.3f}", ha="center", va="bottom", fontsize=8, color=ink)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    np.set_printoptions(precision=4, suppress=True)
    x_train, y_train, x_val, y_val, x_test, y_test = load_mnist()
    print("Dataset:", x_train.shape, x_val.shape, x_test.shape)

    scenarios = {
        "baseline": dict(name="Baseline", seed=7),
        "l1": dict(name="L1 regularization", seed=11, l1_rate=1e-5),
        "l2": dict(name="L2 regularization", seed=13, l2_rate=1e-4),
        "dropout": dict(name="Dropout", seed=17, dropout_rate=0.25),
        "early_stopping": dict(name="Early stopping", seed=19, epochs=20, early_stopping=True),
        "l1_dropout": dict(name="L1 + Dropout", seed=23, l1_rate=1e-5, dropout_rate=0.25),
    }

    results: Dict[str, Dict] = {}
    for key, kwargs in scenarios.items():
        results[key] = train_scenario(
            x_train,
            y_train,
            x_val,
            y_val,
            x_test,
            y_test,
            **kwargs,
        )
        if key != "baseline":
            plot_history(results[key], RESULTS_DIR / f"{key}_history.png")

    plot_summary(results, RESULTS_DIR / "experiment_summary.png")
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (RESULTS_DIR / "model_summary.json").write_text(json.dumps(MODEL_SUMMARY, indent=2), encoding="utf-8")
    print("\nFinal metrics")
    for key, result in results.items():
        metrics = result["metrics"]
        print(f"{key:16s} test_acc={metrics['test_accuracy']:.4f} test_loss={metrics['test_loss']:.4f}")


if __name__ == "__main__":
    main()
