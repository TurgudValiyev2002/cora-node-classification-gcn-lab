from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
URL = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"
ARCHIVE = DATA / "cora.tgz"
EXTRACTED = DATA / "cora"
SEED = 42


def download_cora() -> None:
    DATA.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        print(f"Downloading Cora from {URL}")
        urllib.request.urlretrieve(URL, ARCHIVE)
    if not EXTRACTED.exists():
        with tarfile.open(ARCHIVE, "r:gz") as tar:
            tar.extractall(DATA, filter="data")


def load_cora():
    download_cora()
    content_path = EXTRACTED / "cora.content"
    cites_path = EXTRACTED / "cora.cites"
    raw = pd.read_csv(content_path, sep="\t", header=None)
    paper_ids = raw.iloc[:, 0].astype(str).tolist()
    id_to_idx = {pid: idx for idx, pid in enumerate(paper_ids)}
    features = raw.iloc[:, 1:-1].astype(np.float32).values
    labels_raw = raw.iloc[:, -1].astype(str)
    label_names = sorted(labels_raw.unique())
    label_to_id = {name: idx for idx, name in enumerate(label_names)}
    labels = labels_raw.map(label_to_id).astype(np.int64).values

    edges = []
    cites = pd.read_csv(cites_path, sep="\t", header=None, names=["cited", "citing"], dtype=str)
    for cited, citing in cites.itertuples(index=False):
        if cited in id_to_idx and citing in id_to_idx:
            u = id_to_idx[cited]
            v = id_to_idx[citing]
            edges.append((u, v))
            edges.append((v, u))
    return features, labels, label_names, edges


def normalize_adjacency(n_nodes: int, edges: list[tuple[int, int]]) -> torch.Tensor:
    adj = torch.zeros((n_nodes, n_nodes), dtype=torch.float32)
    for u, v in edges:
        adj[u, v] = 1.0
    adj += torch.eye(n_nodes)
    degree = adj.sum(dim=1)
    d_inv_sqrt = torch.pow(degree, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0
    return d_inv_sqrt[:, None] * adj * d_inv_sqrt[None, :]


class GCN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.5):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = adj @ x
        h = torch.relu(self.linear1(h))
        h = self.dropout(h)
        h = adj @ h
        return self.linear2(h)


def make_splits(labels: np.ndarray):
    idx = np.arange(len(labels))
    train_idx, temp_idx, y_train, y_temp = train_test_split(
        idx, labels, train_size=0.08, stratify=labels, random_state=SEED
    )
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.60, stratify=y_temp, random_state=SEED)
    return train_idx, val_idx, test_idx


def train_gcn(features: np.ndarray, labels: np.ndarray, edges: list[tuple[int, int]]):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    train_idx, val_idx, test_idx = make_splits(labels)
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    adj = normalize_adjacency(len(labels), edges)
    model = GCN(features.shape[1], hidden_dim=32, output_dim=len(np.unique(labels)), dropout=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    loss_fn = nn.CrossEntropyLoss()

    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    patience = 25
    wait = 0
    history = []
    train_t = torch.tensor(train_idx, dtype=torch.long)
    val_t = torch.tensor(val_idx, dtype=torch.long)
    test_t = torch.tensor(test_idx, dtype=torch.long)

    for epoch in range(1, 251):
        model.train()
        optimizer.zero_grad()
        logits = model(x, adj)
        loss = loss_fn(logits[train_t], y[train_t])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(x, adj)
            val_loss = loss_fn(logits[val_t], y[val_t]).item()
            train_pred = logits[train_t].argmax(dim=1).numpy()
            val_pred = logits[val_t].argmax(dim=1).numpy()
        train_acc = accuracy_score(labels[train_idx], train_pred)
        val_acc = accuracy_score(labels[val_idx], val_pred)
        history.append({"epoch": epoch, "train_loss": loss.item(), "val_loss": val_loss, "train_accuracy": train_acc, "val_accuracy": val_acc})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(x, adj)
        pred = logits[test_t].argmax(dim=1).numpy()
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "test_accuracy": accuracy_score(labels[test_idx], pred),
        "test_macro_f1": f1_score(labels[test_idx], pred, average="macro"),
        "best_epoch": best_epoch,
        "epochs_run": epoch,
    }


def logistic_baseline(features: np.ndarray, labels: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray):
    scaler = StandardScaler(with_mean=False)
    x_train = scaler.fit_transform(features[train_idx])
    x_test = scaler.transform(features[test_idx])
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(x_train, labels[train_idx])
    pred = clf.predict(x_test)
    return accuracy_score(labels[test_idx], pred), f1_score(labels[test_idx], pred, average="macro")


def save_plots(history: pd.DataFrame, labels: np.ndarray, edges: list[tuple[int, int]], label_names: list[str]) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(history["epoch"], history["train_accuracy"], label="train")
    plt.plot(history["epoch"], history["val_accuracy"], label="validation")
    plt.ylim(0, 1.02)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Real Cora GCN Training")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "gcn_training_curve.png", dpi=180)
    plt.close()

    g = nx.Graph()
    g.add_nodes_from(range(len(labels)))
    g.add_edges_from(edges[::2])
    sampled = sorted(nx.degree_centrality(g), key=nx.degree_centrality(g).get, reverse=True)[:450]
    sub = g.subgraph(sampled)
    pos = nx.spring_layout(sub, seed=SEED)
    plt.figure(figsize=(8, 7))
    nx.draw_networkx_edges(sub, pos, alpha=0.08, width=0.5)
    nx.draw_networkx_nodes(sub, pos, node_size=22, node_color=labels[sampled], cmap="tab10")
    plt.axis("off")
    plt.title("Real Cora Citation Graph Sample")
    plt.tight_layout()
    plt.savefig(RESULTS / "cora_graph_sample.png", dpi=180)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")
    boxes = [
        ("Cora papers\n2708 nodes", 0.15),
        ("Citation graph\n5429 edges", 0.39),
        ("Bag-of-words\nfeatures", 0.62),
        ("Two-layer\nPyTorch GCN", 0.85),
    ]
    for text, xpos in boxes:
        ax.text(xpos, 0.55, text, ha="center", va="center", fontsize=12, bbox=dict(boxstyle="round,pad=0.45", facecolor="#eef6ff", edgecolor="#336699"))
    for start, end in zip(boxes[:-1], boxes[1:]):
        ax.annotate("", xy=(end[1] - 0.11, 0.55), xytext=(start[1] + 0.11, 0.55), arrowprops=dict(arrowstyle="->", lw=2))
    ax.set_title("Real Cora node classification workflow", fontsize=15)
    fig.tight_layout()
    fig.savefig(ASSETS / "readme_project_overview.png", dpi=180)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    features, labels, label_names, edges = load_cora()
    gcn_result = train_gcn(features, labels, edges)
    log_acc, log_f1 = logistic_baseline(features, labels, gcn_result["train_idx"], gcn_result["test_idx"])

    metrics = pd.DataFrame(
        [
            {"model": "features_only_logistic_regression", "accuracy": round(log_acc, 4), "macro_f1": round(log_f1, 4)},
            {"model": "two_layer_gcn", "accuracy": round(gcn_result["test_accuracy"], 4), "macro_f1": round(gcn_result["test_macro_f1"], 4)},
        ]
    )
    metrics.to_csv(RESULTS / "node_classification_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "nodes": len(labels),
                "directed_edges_raw": len(edges) // 2,
                "features": features.shape[1],
                "classes": len(label_names),
                "train_nodes": len(gcn_result["train_idx"]),
                "validation_nodes": len(gcn_result["val_idx"]),
                "test_nodes": len(gcn_result["test_idx"]),
                "best_epoch": gcn_result["best_epoch"],
                "epochs_run": gcn_result["epochs_run"],
            }
        ]
    ).to_csv(RESULTS / "graph_summary.csv", index=False)
    pd.DataFrame({"class_id": range(len(label_names)), "class_name": label_names, "count": np.bincount(labels)}).to_csv(RESULTS / "class_distribution.csv", index=False)
    gcn_result["history"].to_csv(RESULTS / "gcn_training_history.csv", index=False)
    save_plots(gcn_result["history"], labels, edges, label_names)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
