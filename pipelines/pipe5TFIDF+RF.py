from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


def macro_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.unique(np.concatenate([y_true, y_pred]))
    accuracy = float((y_true == y_pred).mean())
    precisions, recalls, f1s = [], [], []
    for label in labels:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return {
        'accuracy': accuracy,
        'precision_macro': float(np.mean(precisions)),
        'recall_macro': float(np.mean(recalls)),
        'f1_macro': float(np.mean(f1s)),
    }


def run_pipeline(data_path=None):
    if data_path is None:
        data_path = Path(__file__).resolve().parents[1] / 'data' / 'train_with_task_type.csv'

    df = pd.read_csv(data_path)
    df = df[['prompt', 'task_type']].dropna().copy()
    df['prompt'] = df['prompt'].astype(str).str.lower().str.strip()

    X_train, X_test, y_train, y_test = train_test_split(
        df['prompt'], df['task_type'], test_size=0.2, random_state=42, stratify=df['task_type']
    )

    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=2)
    start_train = time.perf_counter()
    X_train_vec = vectorizer.fit_transform(X_train)
    model = RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=1)
    model.fit(X_train_vec, y_train)
    train_time = time.perf_counter() - start_train

    X_test_vec = vectorizer.transform(X_test)
    start_infer = time.perf_counter()
    y_pred = model.predict(X_test_vec)
    inference_time = time.perf_counter() - start_infer

    metrics = macro_metrics(y_test.to_numpy(), y_pred)
    return {
        'pipeline': 'TF-IDF + Random Forest (sklearn)',
        **metrics,
        'train_time_sec': train_time,
        'inference_time_sec': inference_time,
        'test_size': len(y_test),
    }


if __name__ == '__main__':
    print(run_pipeline())
