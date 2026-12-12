"""Modèles du Problème 1 : référence triviale, régression logistique, DNN.

Tous les modèles sont des `Pipeline` scikit-learn : la standardisation y est
ajustée sur l'ensemble d'entraînement uniquement, au moment du `fit`.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

# Pour un réseau minuscule (60 exemples, quelques centaines de poids), le
# parallélisme multi-thread de PyTorch coûte plus qu'il ne rapporte : un seul
# thread divise le temps d'entraînement par plus de 10 et le rend stable.
torch.set_num_threads(1)


# --------------------------------------------------------------------------- #
# Réseau de neurones profond (PyTorch) avec l'interface scikit-learn
# --------------------------------------------------------------------------- #
class DNNClassifier(ClassifierMixin, BaseEstimator):
    """Perceptron multicouche entraîné par descente de gradient (Adam).

    Architecture : entrée -> [Linéaire -> ReLU -> Dropout] x len(hidden) -> Linéaire -> softmax.
    Perte : entropie croisée (log-vraisemblance négative de la loi catégorielle),
    avec régularisation L2 des poids (`weight_decay`).
    L'apprentissage se fait en « full batch » : avec 60 exemples, un mini-batch
    n'apporterait que du bruit supplémentaire.
    """

    def __init__(self, hidden: tuple[int, ...] = (32, 16), dropout: float = 0.2,
                 lr: float = 1e-2, weight_decay: float = 1e-3, epochs: int = 300,
                 seed: int = 0):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.seed = seed

    def _build(self, n_in: int, n_out: int) -> nn.Module:
        layers, width = [], n_in
        for h in self.hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(self.dropout)]
            width = h
        layers.append(nn.Linear(width, n_out))  # logits ; le softmax est dans la perte
        return nn.Sequential(*layers)

    @staticmethod
    def _tensor(X) -> torch.Tensor:
        return torch.as_tensor(np.asarray(X, dtype=np.float32))

    def fit(self, X, y, eval_set: tuple | None = None):
        """Entraîne le réseau. `eval_set=(X_val, y_val)` enregistre seulement la
        perte de validation à chaque époque (diagnostic), sans influencer l'apprentissage."""
        torch.manual_seed(self.seed)
        self.classes_ = np.unique(y)
        Xt = self._tensor(X)
        yt = torch.as_tensor(np.searchsorted(self.classes_, y))
        self.model_ = self._build(Xt.shape[1], len(self.classes_))
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr,
                                     weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss()
        self.history_ = {"train_loss": [], "val_loss": []}
        if eval_set is not None:
            Xv = self._tensor(eval_set[0])
            yv = torch.as_tensor(np.searchsorted(self.classes_, eval_set[1]))

        for _ in range(self.epochs):
            self.model_.train()
            optimizer.zero_grad()
            loss = loss_fn(self.model_(Xt), yt)
            loss.backward()
            optimizer.step()
            if eval_set is not None:
                self.model_.eval()
                with torch.no_grad():
                    self.history_["train_loss"].append(loss_fn(self.model_(Xt), yt).item())
                    self.history_["val_loss"].append(loss_fn(self.model_(Xv), yv).item())
        return self

    def predict_proba(self, X) -> np.ndarray:
        self.model_.eval()
        with torch.no_grad():
            return torch.softmax(self.model_(self._tensor(X)), dim=1).numpy()

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# --------------------------------------------------------------------------- #
# Fabriques de modèles
# --------------------------------------------------------------------------- #
def make_baseline() -> Pipeline:
    """Classifieur trivial : prédit toujours la classe majoritaire de l'entraînement."""
    return make_pipeline(DummyClassifier(strategy="most_frequent"))


def make_logistic_regression(seed: int = 0) -> Pipeline:
    """Régression logistique multinomiale (softmax), régularisée L2 (C = 1)."""
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=1000, random_state=seed))


def make_dnn(seed: int = 0, **params) -> Pipeline:
    return make_pipeline(StandardScaler(), DNNClassifier(seed=seed, **params))


MODELS = {
    "Classe majoritaire": lambda seed: make_baseline(),
    "Régression logistique": make_logistic_regression,
    "DNN": make_dnn,
}
