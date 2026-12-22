"""Обучение на числовых признаках и сравнение на общей тестовой выборке."""
import math

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

SEED = 42
MODELS = {
    "classification": {
        "LogisticRegression": (LogisticRegression, {"max_iter": 1000, "random_state": SEED}),
        "KNeighborsClassifier": (KNeighborsClassifier, {"n_neighbors": 5}),
        "DecisionTreeClassifier": (DecisionTreeClassifier, {"random_state": SEED}),
    },
    "regression": {
        "LinearRegression": (LinearRegression, {}),
        "KNeighborsRegressor": (KNeighborsRegressor, {"n_neighbors": 5}),
        "DecisionTreeRegressor": (DecisionTreeRegressor, {"random_state": SEED}),
    },
}


class TrainingError(ValueError):
    """Сообщение, которое можно показать пользователю."""


def suggest_task(series):
    values = series.dropna()
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        return "classification"
    if values.nunique() <= 20 and (values % 1 == 0).all():
        return "classification"
    return "regression"


def _scores(y, prediction, labels):
    if labels is None:
        return {
            "MAE": metrics.mean_absolute_error(y, prediction),
            "RMSE": metrics.root_mean_squared_error(y, prediction),
            "MSE": metrics.mean_squared_error(y, prediction),
            "R²": metrics.r2_score(y, prediction),
        }
    options = dict(average="macro", zero_division=0, labels=labels)
    if len(labels) == 2:
        options = dict(average="binary", pos_label=labels[1], zero_division=0)
    return {
        "Accuracy": metrics.accuracy_score(y, prediction),
        "Precision": metrics.precision_score(y, prediction, **options),
        "Recall": metrics.recall_score(y, prediction, **options),
        "F1": metrics.f1_score(y, prediction, **options),
    }


def train(df, target, task, model, test_size):
    if target not in df or model not in MODELS.get(task, {}):
        raise TrainingError("Проверьте цель, тип задачи и модель.")
    if not 0.1 <= test_size <= 0.5:
        raise TrainingError("Выберите от 10 до 50 % данных для проверки.")
    data = df.dropna(subset=[target])
    y = data[target]
    if y.nunique() < 2:
        raise TrainingError("Целевой столбец должен содержать минимум два разных значения.")
    X = data.drop(columns=[target]).select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    if X.empty:
        raise TrainingError("Добавьте хотя бы один числовой признак помимо цели.")

    n_test = math.ceil(len(y) * test_size)
    n_train = len(y) - n_test
    labels = None
    if task == "classification":
        if y.nunique() > 50:
            raise TrainingError("Больше 50 классов. Проверьте цель или выберите регрессию.")
        if pd.api.types.is_float_dtype(y) and not (y % 1 == 0).all():
            y = y.astype(str)
        labels = sorted(y.unique().tolist())
        if y.value_counts().min() < 2 or min(n_test, n_train) < len(labels):
            raise TrainingError("Для стратификации нужны минимум два примера каждого класса "
                                "и место для всех классов в обеих выборках. Измените долю теста или данные.")
        baseline = DummyClassifier(strategy="most_frequent")
    else:
        y = pd.to_numeric(y, errors="coerce")
        if not np.isfinite(y).all() or y.nunique() < 2:
            raise TrainingError("Для регрессии выберите разные конечные числовые значения.")
        baseline = DummyRegressor(strategy="mean")
    if min(n_train, n_test) < 2:
        raise TrainingError("Нужно хотя бы две строки в каждой выборке. Измените долю теста.")
    if model.startswith("KNeighbors") and n_train < 5:
        raise TrainingError("Для kNN нужно минимум пять обучающих строк.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y if labels else None
    )
    columns = X_train.dropna(axis=1, how="all").columns.tolist()
    if not columns:
        raise TrainingError("Все числовые признаки в обучающей выборке пусты.")
    X_train, X_test = X_train[columns], X_test[columns]
    factory, params = MODELS[task][model]
    pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), factory(**params))
    try:
        prediction = pipeline.fit(X_train, y_train).predict(X_test)
        reference = baseline.fit(X_train, y_train).predict(X_test)
        scores = _scores(y_test, prediction, labels)
        dummy_scores = _scores(y_test, reference, labels)
        if not all(math.isfinite(v) for v in [*scores.values(), *dummy_scores.values()]):
            raise ValueError
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        raise TrainingError("Не удалось обучить модель. Проверьте диапазон чисел и целевой столбец.") from exc

    results = dict(train=n_train, test=n_test, excluded=len(df) - len(y),
                   baseline=type(baseline).__name__)
    if labels:
        results.update(
            labels=[str(label) for label in labels],
            matrix=metrics.confusion_matrix(y_test, prediction, labels=labels).tolist(),
            baseline_matrix=metrics.confusion_matrix(y_test, reference, labels=labels).tolist(),
        )
    return dict(feature_columns=columns, random_state=SEED, metrics=scores,
                baseline_metrics=dummy_scores, parameters=params, results=results)
