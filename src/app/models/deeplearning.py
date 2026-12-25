"""MLP: PyTorch при наличии, иначе sklearn. PyTorch не является обязательным."""
import numpy as np
try:
    import torch
    from torch import nn
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:
    class TorchMLP:
        def __init__(self, task="regression", hidden_layer_sizes=(128, 64),
                     epochs=80, learning_rate=.001, batch_size=32, random_state=42):
            self.task = task
            self.hidden_layer_sizes = tuple(hidden_layer_sizes)
            self.epochs = int(epochs)
            self.learning_rate = float(learning_rate)
            self.batch_size = int(batch_size)
            self.random_state = int(random_state)

        def fit(self, X, y):
            torch.manual_seed(self.random_state)
            X = np.asarray(X, dtype=np.float32)
            y = np.asarray(y)
            self.n_features_in_ = X.shape[1]
            layers = []
            prev = X.shape[1]
            for width in self.hidden_layer_sizes:
                layers += [nn.Linear(prev, width), nn.ReLU()]
                prev = width
            self.classes_ = np.unique(y) if self.task == "classification" else None
            out = len(self.classes_) if self.task == "classification" else 1
            layers.append(nn.Linear(prev, out))
            self.net_ = nn.Sequential(*layers)
            xt = torch.tensor(X)
            if self.task == "classification":
                yt = torch.tensor(y, dtype=torch.long)
                loss_fn = nn.CrossEntropyLoss()
            else:
                yt = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)
                loss_fn = nn.MSELoss()
            opt = torch.optim.Adam(self.net_.parameters(), lr=self.learning_rate)
            self.net_.train()
            for _ in range(self.epochs):
                order = torch.randperm(len(xt))
                for start in range(0, len(xt), self.batch_size):
                    idx = order[start:start+self.batch_size]
                    opt.zero_grad()
                    pred = self.net_(xt[idx])
                    loss = loss_fn(pred, yt[idx])
                    loss.backward()
                    opt.step()
            return self

        def predict(self, X):
            self.net_.eval()
            with torch.no_grad():
                out = self.net_(torch.tensor(np.asarray(X, dtype=np.float32))).cpu().numpy()
            if self.task == "classification":
                return self.classes_[out.argmax(axis=1)]
            return out.reshape(-1)

        def predict_proba(self, X):
            if self.task != "classification":
                raise AttributeError("predict_proba доступен только для классификации")
            self.net_.eval()
            with torch.no_grad():
                out = self.net_(torch.tensor(np.asarray(X, dtype=np.float32)))
                return torch.softmax(out, dim=1).cpu().numpy()

def make_mlp(task="regression", **kwargs):
    if TORCH_AVAILABLE:
        return TorchMLP(task=task, **kwargs)
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    allowed = {k: v for k, v in kwargs.items() if k in {"hidden_layer_sizes", "max_iter", "random_state", "learning_rate_init", "batch_size"}}
    allowed.setdefault("hidden_layer_sizes", (128, 64))
    allowed.setdefault("random_state", 42)
    if task == "classification":
        return MLPClassifier(max_iter=allowed.pop("max_iter", kwargs.get("epochs", 250)), **allowed)
    return MLPRegressor(max_iter=allowed.pop("max_iter", kwargs.get("epochs", 250)), **allowed)
