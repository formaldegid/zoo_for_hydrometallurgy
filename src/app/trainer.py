import time
import io
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, r2_score, mean_squared_error, mean_absolute_error)
from sklearn.inspection import permutation_importance

def evaluate_model(model, prepared, task):
    start = time.perf_counter()
    model.fit(prepared["X_train"], prepared["y_train"])
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    pred = model.predict(prepared["X_test"])
    predict_seconds = time.perf_counter() - start
    y = prepared["y_test"]
    if task == "classification":
        metrics = {
            "accuracy": float(accuracy_score(y, pred)),
            "precision_weighted": float(precision_score(y, pred, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(y, pred, average="weighted", zero_division=0)),
            "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        }
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(prepared["X_test"])
                metrics["roc_auc"] = float(roc_auc_score(y, proba[:, 1])) if proba.shape[1] == 2 else float(roc_auc_score(y, proba, multi_class="ovr", average="weighted"))
            except Exception:
                pass
        primary = "f1_weighted"
    else:
        metrics = {
            "r2": float(r2_score(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": float(mean_absolute_error(y, pred)),
        }
        primary = "mae"
    metrics["fit_seconds"] = float(fit_seconds)
    metrics["predict_seconds"] = float(predict_seconds)
    try:
        score = "f1_weighted" if task == "classification" else "neg_mean_absolute_error"
        pi = permutation_importance(model, prepared["X_test"], y, n_repeats=3, random_state=42, scoring=score, n_jobs=1)
        names = prepared["feature_names"]
        importance = {str(names[i]): float(pi.importances_mean[i]) for i in np.argsort(pi.importances_mean)[::-1][:12]}
    except Exception:
        importance = {}
    # Диагностический график сохраняется как PNG в base64 для интерфейса и архива.
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    if task == "classification":
        cm = confusion_matrix(y, pred)
        ax.imshow(cm, cmap="Blues")
        ax.set_title("Матрица ошибок")
        ax.set_xlabel("Предсказано")
        ax.set_ylabel("Истинное значение")
        for row in range(cm.shape[0]):
            for col in range(cm.shape[1]):
                ax.text(col, row, str(cm[row, col]), ha="center", va="center")
    else:
        ax.scatter(y, pred, alpha=.65)
        low = min(float(np.min(y)), float(np.min(pred)))
        high = max(float(np.max(y)), float(np.max(pred)))
        ax.plot([low, high], [low, high], "r--")
        ax.set_title("Истинные значения и предсказания")
        ax.set_xlabel("Истинное значение")
        ax.set_ylabel("Предсказание")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    diagnostic_png = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"model": model, "metrics": metrics, "primary_metric": primary,
            "primary_value": metrics[primary], "importance": importance,
            "diagnostic_png": diagnostic_png,
            "y_true": np.asarray(y).tolist(), "y_pred": np.asarray(pred).tolist()}
