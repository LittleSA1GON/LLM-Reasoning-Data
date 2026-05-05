
from pathlib import Path
import re
import time
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)
PAD_ID = 0
UNK_ID = 1
MAX_TOKENS = 80
MAX_VOCAB = 3000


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
        "accuracy": accuracy,
        "precision_macro": float(np.mean(precisions)),
        "recall_macro": float(np.mean(recalls)),
        "f1_macro": float(np.mean(f1s)),
    }


def tokenize(text):
    return re.findall(r"\b\w+\b", str(text).lower())[:MAX_TOKENS]


def build_vocab(tokenized_texts):
    counter = Counter()
    for tokens in tokenized_texts:
        counter.update(tokens)
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for token, _ in counter.most_common(MAX_VOCAB - 2):
        vocab[token] = len(vocab)
    return vocab


def encode_tokens(tokens, vocab):
    ids = [vocab.get(tok, UNK_ID) for tok in tokens]
    return ids if ids else [UNK_ID]


class PackedTextDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def collate_batch(batch):
    token_tensors = []
    offsets = [0]
    labels = []
    total = 0
    for token_ids, label in batch:
        ids = torch.tensor(token_ids, dtype=torch.long)
        token_tensors.append(ids)
        labels.append(label)
        total += len(ids)
        offsets.append(total)
    tokens = torch.cat(token_tensors)
    offsets = torch.tensor(offsets[:-1], dtype=torch.long)
    labels = torch.tensor(labels, dtype=torch.long)
    return tokens, offsets, labels


class EmbeddingNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean")
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, tokens, offsets):
        pooled = self.embedding(tokens, offsets)
        return self.classifier(pooled)


def run_pipeline(data_path=None):
    if data_path is None:
        data_path = Path(__file__).resolve().parents[1] / "data" / "train_with_task_type.csv"

    torch.manual_seed(42)
    np.random.seed(42)

    df = pd.read_csv(data_path)
    df = df[["prompt", "task_type"]].dropna().copy()
    df["prompt"] = df["prompt"].astype(str).str.lower().str.strip()

    X_train, X_test, y_train, y_test = train_test_split(
        df["prompt"],
        df["task_type"],
        test_size=0.2,
        random_state=42,
        stratify=df["task_type"],
    )

    label_names = sorted(y_train.unique())
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    y_train_ids = np.array([label_to_id[label] for label in y_train], dtype=np.int64)
    y_test_ids = np.array([label_to_id[label] for label in y_test], dtype=np.int64)

    train_tokens = [tokenize(text) for text in X_train]
    test_tokens = [tokenize(text) for text in X_test]
    vocab = build_vocab(train_tokens)

    X_train_ids = [encode_tokens(tokens, vocab) for tokens in train_tokens]
    X_test_ids = [encode_tokens(tokens, vocab) for tokens in test_tokens]

    train_loader = DataLoader(PackedTextDataset(X_train_ids, y_train_ids), batch_size=128, shuffle=True, collate_fn=collate_batch)
    test_loader = DataLoader(PackedTextDataset(X_test_ids, y_test_ids), batch_size=128, shuffle=False, collate_fn=collate_batch)

    start_train = time.perf_counter()
    model = EmbeddingNNClassifier(vocab_size=len(vocab), embed_dim=32, num_classes=len(label_names))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(3):
        for tokens, offsets, labels in train_loader:
            logits = model(tokens, offsets)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    train_time = time.perf_counter() - start_train

    start_infer = time.perf_counter()
    model.eval()
    preds = []
    with torch.no_grad():
        for tokens, offsets, _ in test_loader:
            logits = model(tokens, offsets)
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    y_pred_ids = np.concatenate(preds)
    inference_time = time.perf_counter() - start_infer

    metrics = macro_metrics(y_test_ids, y_pred_ids, len(label_names))
    return {
        "pipeline": "Word Embeddings + Neural Network (PyTorch)",
        **metrics,
        "train_time_sec": train_time,
        "inference_time_sec": inference_time,
        "test_size": len(y_test_ids),
    }


if __name__ == "__main__":
    results = run_pipeline()
    for key, value in results.items():
        print(f"{key}: {value}")
