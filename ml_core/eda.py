"""Компактная сводка. В браузер передаются частоты, а не все строки."""
import numpy as np
import pandas as pd


def summary(df):
    clean = df.replace([np.inf, -np.inf], np.nan)
    numbers = clean.select_dtypes(include="number")
    categories = clean.drop(columns=numbers.columns)
    preview = df.head(10).astype(object)
    stats = numbers.describe().T if len(numbers.columns) else pd.DataFrame()
    frequencies = []
    for name in categories:
        counts = categories[name].value_counts()
        frequencies.append((name, len(counts), list(counts.head(20).items())))
    return {
        "columns": df.columns.tolist(),
        "rows": preview.where(preview.notna(), "—").values.tolist(),
        "types": [(name, str(df[name].dtype), int(df[name].isna().sum()),
                   int(df[name].nunique())) for name in df],
        "statistics": list(zip(stats.index, stats.values.tolist())),
        "frequencies": frequencies,
        "numeric": numbers,
    }


def histogram(series):
    data = series.dropna().to_numpy(dtype=float)
    if not len(data):
        return None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            counts, edges = np.histogram(data, bins=min(24, max(1, int(len(data)**0.5))))
    except (ValueError, FloatingPointError, IndexError, OverflowError):
        return None
    return ((edges[:-1] / 2 + edges[1:] / 2).tolist(), counts.tolist())
