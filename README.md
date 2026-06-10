# Cora-Style Node Classification with Graph Smoothing

![Project overview](assets/readme_project_overview.png)

Figure: node-classification workflow using features and graph-smoothed features.


## Motivation

Node classification is a central task in graph neural networks. The goal is to predict node labels using both node features and graph structure.

## Project Goal

We compared a feature-only classifier with a graph-smoothed feature classifier. This gives a simple approximation of the idea behind graph convolution: node representations can improve by mixing information from neighbors.

## Dataset

We used a controlled Cora-style citation graph with 240 nodes, 3 classes, and 24-dimensional node features. It is not the real Cora dataset. The graph has stronger connections inside the same class and weaker connections across classes.

## Tools

Python, NumPy, pandas, scikit-learn, NetworkX, and matplotlib.

## Method

We trained logistic regression on original node features and on graph-smoothed features. Graph smoothing combined each node's features with the average features of its neighbors.

## Hyperparameters

- Classes: 3
- Nodes per class: 80
- Feature dimension: 24
- Test split: 35 percent
- Smoothing weight: `alpha=0.6`
- Classifier: `LogisticRegression(max_iter=1000, random_state=42)`

## Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Features only logistic regression | 1.0000 | 1.0000 |
| Graph-smoothed features | 1.0000 | 1.0000 |

The graph has 240 nodes, 603 edges, density 0.0210, and 3 classes.

## Interpretation

Both models achieved perfect accuracy because the controlled node features are already highly separable. Graph smoothing did not improve the score, but it demonstrates how neighbor information can be included.

## Conclusion

This project explains the intuition behind GCN-style representation mixing. A stronger version should use the real Cora dataset and a true GCN implementation in PyTorch Geometric.

## How To Run

```bash
pip install -r requirements.txt
python 1_cora_style_node_classification.py
```
