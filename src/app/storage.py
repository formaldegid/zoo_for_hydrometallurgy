from pathlib import Path
import json, joblib, pandas as pd
from datetime import datetime

def save_experiment(folder, prepared, results, errors, winner, metric):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    exp_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = folder / exp_id
    exp_dir.mkdir()
    metadata = {"winner": winner, "selection_metric": metric, "errors": errors,
                "results": {k: {kk: vv for kk, vv in v.items() if kk not in {"model", "y_true", "y_pred"}} for k, v in results.items()},
                "target": prepared["target"], "task": prepared["task"],
                "feature_names": prepared["feature_names"]}
    (exp_dir / "experiment.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    if winner:
        joblib.dump({"model": results[winner]["model"], "preprocessor": prepared["preprocessor"],
                     "target_encoder": prepared["target_encoder"], "target": prepared["target"],
                     "task": prepared["task"], "input_columns": prepared["input_columns"],
                     "feature_names": prepared["feature_names"]}, exp_dir / "best_model.joblib")
    for key, result in results.items():
        pd.DataFrame({"y_true": result["y_true"], "y_pred": result["y_pred"]}).to_csv(exp_dir / f"{key}_predictions.csv", index=False)
    return exp_dir

SETTINGS_PATH = Path.home() / ".rare_earth_ai_zoo" / "settings.json"

def load_app_settings() -> dict:
    if not SETTINGS_PATH.is_file():
        return {}
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}

def save_app_settings(updates: dict) -> None:
    current = load_app_settings()
    current.update(updates)
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(SETTINGS_PATH)
