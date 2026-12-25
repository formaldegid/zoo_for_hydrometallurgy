from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor, VotingClassifier,
    VotingRegressor, StackingClassifier, StackingRegressor, ExtraTreesClassifier,
    ExtraTreesRegressor, HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from .deeplearning import make_mlp, TORCH_AVAILABLE

def available_models(task):
    if task == "classification":
        return {
            "logreg": ("Логистическая регрессия", "Линейные"),
            "tree": ("Дерево решений", "Деревья"),
            "rf": ("Случайный лес", "Ансамбли"),
            "extra": ("Extra Trees", "Ансамбли"),
            "gb": ("Градиентный бустинг", "Ансамбли"),
            "knn": ("K ближайших соседей", "Метрические"),
            "svm": ("SVM (RBF)", "Метрические"),
            "mlp": ("MLP (PyTorch)" if TORCH_AVAILABLE else "MLP (sklearn)", "Нейросети"),
            "voting": ("Voting ensemble", "Гибридные"),
            "stacking": ("Stacking ensemble", "Гибридные"),
        }
    return {
        "linear": ("Линейная регрессия", "Линейные"),
        "ridge": ("Ridge", "Линейные"),
        "lasso": ("Lasso", "Линейные"),
        "tree": ("Дерево решений", "Деревья"),
        "rf": ("Случайный лес", "Ансамбли"),
        "extra": ("Extra Trees", "Ансамбли"),
        "gb": ("Градиентный бустинг", "Ансамбли"),
        "hgb": ("HistGradientBoosting", "Ансамбли"),
        "knn": ("K ближайших соседей", "Метрические"),
        "svm": ("SVR (RBF)", "Метрические"),
        "mlp": ("MLP (PyTorch)" if TORCH_AVAILABLE else "MLP (sklearn)", "Нейросети"),
        "voting": ("Voting ensemble", "Гибридные"),
        "stacking": ("Stacking ensemble", "Гибридные"),
    }

def build_model(key, task):
    seed = 42
    if key == "logreg": return LogisticRegression(max_iter=2000, random_state=seed)
    if key == "linear": return LinearRegression()
    if key == "ridge": return Ridge()
    if key == "lasso": return Lasso(max_iter=5000)
    if key == "tree":
        return DecisionTreeClassifier(random_state=seed) if task == "classification" else DecisionTreeRegressor(random_state=seed)
    if key == "rf":
        cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
        return cls(n_estimators=250, random_state=seed, n_jobs=1)
    if key == "extra":
        cls = ExtraTreesClassifier if task == "classification" else ExtraTreesRegressor
        return cls(n_estimators=250, random_state=seed, n_jobs=1)
    if key == "gb":
        cls = GradientBoostingClassifier if task == "classification" else GradientBoostingRegressor
        return cls(random_state=seed)
    if key == "hgb":
        cls = HistGradientBoostingClassifier if task == "classification" else HistGradientBoostingRegressor
        return cls(random_state=seed)
    if key == "knn":
        return KNeighborsClassifier(n_neighbors=5) if task == "classification" else KNeighborsRegressor(n_neighbors=5)
    if key == "svm": return SVC(probability=True) if task == "classification" else SVR()
    if key == "mlp": return make_mlp(task=task, epochs=80, hidden_layer_sizes=(128, 64))
    bases = ([("lr", LogisticRegression(max_iter=2000)),
              ("rf", RandomForestClassifier(n_estimators=120, random_state=seed, n_jobs=1)),
              ("gb", GradientBoostingClassifier(random_state=seed))]
             if task == "classification" else
             [("ridge", Ridge()),
              ("rf", RandomForestRegressor(n_estimators=120, random_state=seed, n_jobs=1)),
              ("gb", GradientBoostingRegressor(random_state=seed))])
    if key == "voting":
        return VotingClassifier(bases, voting="soft") if task == "classification" else VotingRegressor(bases)
    if key == "stacking":
        return StackingClassifier(bases, final_estimator=LogisticRegression(max_iter=1500)) if task == "classification" else StackingRegressor(bases, final_estimator=Ridge())
    raise KeyError(f"Неизвестная модель: {key}")
