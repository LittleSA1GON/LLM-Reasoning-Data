from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)


def macro_metrics(y_true, y_pred, num_classes):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    accuracy = float((y_true == y_pred).mean())
    precisions, recalls, f1s = [], [], []
    for class_id in range(num_classes):
        tp = np.sum((y_true == class_id) & (y_pred == class_id))
        fp = np.sum((y_true != class_id) & (y_pred == class_id))
        fn = np.sum((y_true == class_id) & (y_pred != class_id))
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
        df['prompt'],
        df['task_type'],
        test_size=0.2,
        random_state=42,
        stratify=df['task_type'],
    )

    label_names = sorted(y_train.unique())
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    y_train_ids = np.array([label_to_id[label] for label in y_train], dtype=np.int64)
    y_test_ids = np.array([label_to_id[label] for label in y_test], dtype=np.int64)

    vectorizer = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=2)

    start_train = time.perf_counter()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    x_train = torch.tensor(X_train_tfidf.toarray(), dtype=torch.float32)
    x_test = torch.tensor(X_test_tfidf.toarray(), dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_ids, dtype=torch.long)

    num_classes = len(label_names)
    vocab_size = x_train.shape[1]
    alpha = 1.0

    class_doc_counts = torch.bincount(y_train_tensor, minlength=num_classes).float()
    class_log_prior = torch.log((class_doc_counts + alpha) / (len(y_train_tensor) + alpha * num_classes))

    feature_counts = torch.zeros((num_classes, vocab_size), dtype=torch.float32)
    for class_id in range(num_classes):
        class_rows = x_train[y_train_tensor == class_id]
        feature_counts[class_id] = class_rows.sum(dim=0) + alpha

    feature_log_prob = torch.log(feature_counts / feature_counts.sum(dim=1, keepdim=True))
    train_time = time.perf_counter() - start_train

    start_infer = time.perf_counter()
    scores = x_test @ feature_log_prob.T + class_log_prior
    y_pred_ids = torch.argmax(scores, dim=1).cpu().numpy()
    inference_time = time.perf_counter() - start_infer

    metrics = macro_metrics(y_test_ids, y_pred_ids, num_classes)
    return {
        'pipeline': 'TF-IDF + Multinomial Naive Bayes (PyTorch)',
        **metrics,
        'train_time_sec': train_time,
        'inference_time_sec': inference_time,
        'test_size': len(y_test_ids),
    }


if __name__ == '__main__':
    results = run_pipeline()
    for key, value in results.items():
        print(f'{key}: {value}')
