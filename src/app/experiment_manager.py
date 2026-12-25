from concurrent.futures import ThreadPoolExecutor, as_completed
from threadpoolctl import threadpool_limits
from .models.registry import build_model
from .trainer import evaluate_model

def run_zoo(prepared, task, model_keys, max_workers=None, progress_callback=None):
    """Конкурентное обучение: каждая модель получает одинаковый train/test split."""
    results, errors = {}, {}
    workers = max_workers or min(4, max(1, len(model_keys)))
    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="model-zoo") as pool:
            future_map = {pool.submit(_fit_one, key, task, prepared): key for key in model_keys}
            total = len(future_map)
            for i, future in enumerate(as_completed(future_map), 1):
                key = future_map[future]
                try:
                    results[key] = future.result()
                except Exception as exc:
                    errors[key] = f"{type(exc).__name__}: {exc}"
                if progress_callback:
                    progress_callback(i, total, key)
    return results, errors

def _fit_one(key, task, prepared):
    model = build_model(key, task)
    return evaluate_model(model, prepared, task)

def choose_winner(results, task, metric=None):
    if not results:
        return None, None
    metric = metric or ("f1_weighted" if task == "classification" else "mae")
    if metric not in next(iter(results.values()))["metrics"]:
        raise ValueError(f"Метрика {metric} недоступна для этой задачи.")
    reverse = metric in {"f1_weighted", "accuracy", "precision_weighted", "recall_weighted", "roc_auc", "r2"}
    key = max(results, key=lambda k: results[k]["metrics"].get(metric, float("-inf"))) if reverse else min(results, key=lambda k: results[k]["metrics"].get(metric, float("inf")))
    return key, metric
