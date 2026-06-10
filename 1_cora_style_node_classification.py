from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RESULTS = Path("results")
RNG = np.random.default_rng(42)

def make_graph(n_classes=3, per_class=80, feat_dim=24):
    n = n_classes * per_class
    labels = np.repeat(np.arange(n_classes), per_class)
    centers = RNG.normal(0, 1, (n_classes, feat_dim))
    features = centers[labels] + RNG.normal(0, 0.75, (n, feat_dim))
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            p = 0.045 if labels[i] == labels[j] else 0.006
            if RNG.random() < p:
                g.add_edge(i, j)
    return g, features, labels

def smooth_features(g, x, alpha=0.6):
    out = x.copy()
    for node in g.nodes:
        neigh = list(g.neighbors(node))
        if neigh:
            out[node] = alpha * x[node] + (1 - alpha) * x[neigh].mean(axis=0)
    return out

def main():
    RESULTS.mkdir(exist_ok=True)
    g, x, y = make_graph()
    x_smooth = smooth_features(g, x, alpha=0.6)
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=0.35, stratify=y, random_state=42)
    rows = []
    for name, feats in [("features_only_logistic_regression", x), ("graph_smoothed_features", x_smooth)]:
        scaler = StandardScaler()
        train_x = scaler.fit_transform(feats[train_idx])
        test_x = scaler.transform(feats[test_idx])
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(train_x, y[train_idx])
        pred = clf.predict(test_x)
        rows.append({"model": name, "accuracy": round(accuracy_score(y[test_idx], pred), 4), "macro_f1": round(f1_score(y[test_idx], pred, average="macro"), 4)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS / "node_classification_metrics.csv", index=False)
    pd.DataFrame([{"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "density": round(nx.density(g), 4), "classes": len(set(y))}]).to_csv(RESULTS / "graph_summary.csv", index=False)
    pd.DataFrame({"node": range(len(y)), "label": y, "degree": [g.degree[n] for n in range(len(y))]}).to_csv(RESULTS / "node_table.csv", index=False)
    plt.figure(figsize=(6,4))
    plt.bar(metrics["model"], metrics["accuracy"], color=["#3d6fb6", "#4a8f5a"])
    plt.ylim(0,1.05)
    plt.ylabel("Accuracy")
    plt.title("Cora-Style Node Classification")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(RESULTS / "accuracy_comparison.png", dpi=160)
    pos = nx.spring_layout(g, seed=42)
    plt.figure(figsize=(7,6))
    nx.draw_networkx_edges(g, pos, alpha=0.12, width=0.5)
    nx.draw_networkx_nodes(g, pos, node_size=35, node_color=y, cmap="viridis")
    plt.axis("off")
    plt.title("Cora-Style Citation Graph")
    plt.tight_layout()
    plt.savefig(RESULTS / "graph_visualization.png", dpi=180)
    print(metrics.to_string(index=False))

if __name__ == "__main__":
    main()
