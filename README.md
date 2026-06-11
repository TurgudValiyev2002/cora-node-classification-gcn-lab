# Real Cora Node Classification with a GCN

![Project overview](assets/readme_project_overview.png)

Figure: Cora papers are represented as nodes, citation links form the graph, bag-of-words vectors are node features, and a two-layer GCN predicts paper topics.

## Motivation

The earlier version used a synthetic Cora-style graph and produced perfect accuracy. That was not a useful graph neural network result. This version uses the real Cora citation dataset and trains a real two-layer GCN in PyTorch.

## Project Goal

We compare a feature-only logistic regression baseline with a graph convolutional network. The goal is to test whether using graph structure improves node classification.

## Dataset

We use the real Cora citation network from the LINQS dataset collection.

- Nodes: 2,708 papers
- Raw citation edges: 5,429
- Features: 1,433 bag-of-words indicators
- Classes: 7 paper topics
- Train nodes: 216
- Validation nodes: 996
- Test nodes: 1,496

The dataset is downloaded into `data/`, which is ignored by Git.

## Tools

Python, PyTorch, NetworkX, NumPy, pandas, scikit-learn, and matplotlib.

## Methods

We evaluated:

- Logistic regression on paper features only
- Two-layer GCN using normalized citation adjacency

The GCN uses:

- Hidden dimension: 32
- Dropout: 0.5
- Optimizer: Adam
- Learning rate: 0.01
- Weight decay: 0.0005
- Early stopping patience: 25 epochs

## Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Features-only logistic regression | 0.5842 | 0.5388 |
| Two-layer GCN | 0.8382 | 0.8191 |

![GCN training curve](results/gcn_training_curve.png)

![Cora graph sample](results/cora_graph_sample.png)

Result files:

- `results/node_classification_metrics.csv`
- `results/graph_summary.csv`
- `results/class_distribution.csv`
- `results/gcn_training_history.csv`

## Interpretation

The result is now realistic and meaningful. The feature-only baseline is much lower because it ignores citation structure. The GCN improves accuracy by using neighbors through the normalized adjacency matrix.

This does not mean the GCN is perfect. The split is small on training labels, and performance depends on the split, hidden size, and early stopping. But unlike the old synthetic version, this is a real graph learning experiment.

## Conclusion

This project now uses real Cora and a true GCN. The main finding is that graph structure helps node classification: the GCN reaches 83.82% accuracy compared with 58.42% for feature-only logistic regression.

## How To Run

```bash
pip install -r requirements.txt
python 1_real_cora_gcn.py
```
