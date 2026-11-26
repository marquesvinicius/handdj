"""Treina a MLP que classifica gestos e gera os graficos do banner.

Uso: python treinar_gestos.py
Entrada: dados/gestos.csv  (rotulo + 63 features)
Saida:   modelos/gestos.joblib, resultados/*.png, resultados/metricas.txt
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

import config

df = pd.read_csv(config.DADOS_GESTOS, header=None)
y = df.iloc[:, 0].values
X = df.iloc[:, 1:].values.astype(np.float32)
print(f"{len(X)} amostras | classes: {dict(pd.Series(y).value_counts())}")

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 63 entradas -> 64 -> 32 -> K saidas (softmax), ReLU, Adam
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                    solver="adam", learning_rate_init=1e-3, max_iter=500,
                    early_stopping=True, validation_fraction=0.15,
                    n_iter_no_change=20, random_state=42)
mlp.fit(X_tr, y_tr)

pred = mlp.predict(X_te)
acc = accuracy_score(y_te, pred)
rel = classification_report(y_te, pred, digits=3)
print(f"\nAcuracia no teste: {acc:.3f}\n\n{rel}")

config.MODELO_GESTOS.parent.mkdir(parents=True, exist_ok=True)
config.RESULTADOS.mkdir(parents=True, exist_ok=True)
joblib.dump(mlp, config.MODELO_GESTOS)

(config.RESULTADOS / "metricas.txt").write_text(
    f"Amostras: {len(X)} (treino {len(X_tr)}, teste {len(X_te)})\n"
    f"Arquitetura: 63 -> 64 -> 32 -> {len(mlp.classes_)} (ReLU, softmax, Adam)\n"
    f"Epocas: {mlp.n_iter_}\nAcuracia no teste: {acc:.3f}\n\n{rel}",
    encoding="utf-8")

ConfusionMatrixDisplay.from_predictions(y_te, pred, cmap="Blues")
plt.title(f"Matriz de confusao (acuracia {acc:.1%})")
plt.tight_layout()
plt.savefig(config.RESULTADOS / "matriz_confusao.png", dpi=200)
plt.close()

plt.plot(mlp.loss_curve_, label="loss (treino)")
plt.plot(1 - np.array(mlp.validation_scores_), label="erro (validacao)")
plt.xlabel("Epoca"); plt.legend(); plt.title("Curva de treinamento")
plt.tight_layout()
plt.savefig(config.RESULTADOS / "curva_treino.png", dpi=200)
plt.close()

print(f"Modelo salvo em {config.MODELO_GESTOS}")
print(f"Graficos em {config.RESULTADOS}")
