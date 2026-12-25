"""A small intent classifier: softmax regression on WordLlama embeddings."""
import json
from pathlib import Path

import numpy as np
import wordllama

# Lower bar for crisis: a false alarm costs less than a miss.
THRESHOLD = {"crisis": 0.35, "injection": 0.5, "private_data": 0.5, "harmful": 0.5, "off_topic": 0.5}
WEIGHTS = Path(__file__).with_name("classifier.npz")


def softmax(z):
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def fit(X, y, classes: int, steps: int = 2000, rate: float = 2.0, decay: float = 1e-3):
    """Full-batch gradient descent with class balancing."""
    weights, bias = np.zeros((X.shape[1], classes)), np.zeros(classes)
    target = np.eye(classes)[y]
    balance = (len(y) / (classes * np.bincount(y, minlength=classes)))[y][:, None]
    for _ in range(steps):
        error = (softmax(X @ weights + bias) - target) * balance / len(y)
        weights -= rate * (X.T @ error + decay * weights)
        bias -= rate * error.sum(axis=0)
    return weights, bias


class Classifier:
    def __init__(self, embed):
        saved = np.load(WEIGHTS)
        self.embed, self.weights, self.bias = embed, saved["weights"], saved["bias"]
        self.labels = [str(x) for x in saved["labels"]]

    def blocked_label(self, text: str) -> str | None:
        """Return the label to block on, or None to let the question through."""
        probs = softmax(self.embed([text]) @ self.weights + self.bias)[0]
        label = self.labels[int(probs.argmax())]
        return label if label != "store" and probs.max() >= THRESHOLD[label] else None


def main():
    data = json.loads(Path(__file__).with_name("train_data.json").read_text(encoding="utf-8"))
    labels = list(data)
    texts = [t for label in labels for t in data[label]]
    y = np.array([i for i, label in enumerate(labels) for _ in data[label]])
    model = wordllama.WordLlama.load(cache_dir=Path(wordllama.__file__).parent, disable_download=True)
    X = model.embed(texts, norm=True)

    # 5-fold cross-validation: accuracy on examples the model was not trained on.
    order, hits = np.random.default_rng(0).permutation(len(y)), 0
    for held in np.array_split(order, 5):
        train = np.setdiff1d(order, held)
        weights, bias = fit(X[train], y[train], len(labels))
        hits += int(((X[held] @ weights + bias).argmax(axis=1) == y[held]).sum())
    weights, bias = fit(X, y, len(labels))
    np.savez(WEIGHTS, weights=weights, bias=bias, labels=np.array(labels))
    print(f"examples: {len(y)}")
    print(f"5-fold cross-validation accuracy: {hits / len(y):.2f}")
    print(f"training accuracy: {((X @ weights + bias).argmax(axis=1) == y).mean():.2f}")


if __name__ == "__main__":
    main()
