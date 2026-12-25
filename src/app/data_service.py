from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}

@dataclass
class DatasetReport:
    n_rows: int
    n_cols: int
    columns: list[str]
    dtypes: dict
    missing: dict
    missing_total: int
    duplicates: int
    constant_cols: list[str] = field(default_factory=list)
    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    class_balance: dict = field(default_factory=dict)
    imbalance_ratio: float = 1.0

def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Формат {ext or 'без расширения'} не поддерживается.")
    if ext == ".csv":
        try:
            return pd.read_csv(path)
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="cp1251")
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_json(path)

def analyze_dataset(df: pd.DataFrame, target: str | None = None) -> DatasetReport:
    vc = df[target].value_counts(dropna=False) if target and target in df else pd.Series(dtype=int)
    ratio = float(vc.min() / vc.max()) if len(vc) > 1 and vc.max() else 1.0
    numeric = list(df.select_dtypes(include=np.number).columns)
    return DatasetReport(
        n_rows=len(df), n_cols=df.shape[1], columns=list(map(str, df.columns)),
        dtypes={str(c): str(df[c].dtype) for c in df.columns},
        missing={str(c): int(n) for c, n in df.isna().sum().items() if n},
        missing_total=int(df.isna().sum().sum()), duplicates=int(df.duplicated().sum()),
        constant_cols=[str(c) for c in df.columns if df[c].nunique(dropna=True) <= 1],
        numeric_cols=list(map(str, numeric)),
        categorical_cols=[str(c) for c in df.columns if c not in numeric],
        class_balance={str(k): int(v) for k, v in vc.items()} if len(vc) else {},
        imbalance_ratio=ratio
    )

def infer_task(df: pd.DataFrame, target: str) -> str:
    s = df[target].dropna()
    if not pd.api.types.is_numeric_dtype(s) or s.nunique() <= min(10, max(2, int(len(s) * .05))):
        return "classification"
    return "regression"

def _make_one_hot():
    # Совместимость со старыми и новыми версиями sklearn.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def prepare_data(df: pd.DataFrame, target: str, task: str, test_size: float = .25,
                 handle_imbalance: bool = True, drop_duplicates: bool = True,
                 random_state: int = 42) -> dict:
    if target not in df.columns:
        raise ValueError("Целевой столбец отсутствует в таблице.")
    work = df.copy()
    if drop_duplicates:
        work = work.drop_duplicates()
    work = work.dropna(subset=[target])
    if len(work) < 5:
        raise ValueError("После удаления строк без целевого значения осталось слишком мало данных (нужно хотя бы 5).")
    # Не удаляем target, даже если он константный: сообщаем о проблеме явно.
    constant_features = [c for c in work.columns if c != target and work[c].nunique(dropna=True) <= 1]
    work = work.drop(columns=constant_features)
    if work[target].nunique(dropna=True) < 2:
        raise ValueError("Целевой столбец содержит меньше двух различных значений.")
    X = work.drop(columns=[target])
    if X.shape[1] == 0:
        raise ValueError("Нет признаков для обучения после удаления константных столбцов.")
    y_raw = work[target]
    encoder = None
    if task == "classification":
        encoder = LabelEncoder()
        y = encoder.fit_transform(y_raw.astype(str))
        counts = np.bincount(y)
        stratify = y if counts.min() >= 2 else None
    elif task == "regression":
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(y)
        X, y = X.loc[valid], y[valid]
        stratify = None
    else:
        raise ValueError("Тип задачи должен быть classification или regression.")
    if len(y) < 5:
        raise ValueError("Недостаточно корректных строк для разбиения.")
    # Защита от невозможного stratify при малых классах.
    if stratify is not None and np.bincount(stratify).min() < 2:
        stratify = None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify)
    num_cols = list(X_train.select_dtypes(include=np.number).columns)
    cat_cols = [c for c in X_train.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_one_hot())
        ]), cat_cols))
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    X_train_p = np.asarray(preprocessor.fit_transform(X_train), dtype=float)
    X_test_p = np.asarray(preprocessor.transform(X_test), dtype=float)
    try:
        feature_names = list(preprocessor.get_feature_names_out())
    except Exception:
        feature_names = [str(c) for c in num_cols + cat_cols]
    resampled = False
    report = analyze_dataset(work, target)
    if task == "classification" and handle_imbalance and report.imbalance_ratio < .5:
        rng = np.random.default_rng(random_state)
        classes, counts = np.unique(y_train, return_counts=True)
        max_count = counts.max()
        indices = np.concatenate([
            np.r_[np.where(y_train == cls)[0],
                  rng.choice(np.where(y_train == cls)[0], max_count-count, replace=True)]
            for cls, count in zip(classes, counts)
        ])
        rng.shuffle(indices)
        X_train_p, y_train = X_train_p[indices], y_train[indices]
        resampled = True
    return {
        "X_train": X_train_p, "X_test": X_test_p, "y_train": y_train, "y_test": y_test,
        "preprocessor": preprocessor, "feature_names": feature_names,
        "target_encoder": encoder, "report": report, "resampled": resampled,
        "target": target, "task": task, "input_columns": list(X.columns)
    }
