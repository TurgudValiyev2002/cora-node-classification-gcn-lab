# Report: Cora-Style Node Classification

## Motivation

We studied node classification to understand how graph structure can support prediction.

## Dataset

The dataset is a controlled Cora-style graph with 240 nodes, 603 edges, 3 classes, and 24-dimensional features.

## Method

We compared logistic regression on original node features with logistic regression on graph-smoothed features.

## Hyperparameters

The test split was 35 percent. Graph smoothing used `alpha=0.6`. Logistic regression used `max_iter=1000`.

## Results

Both models achieved 1.0000 accuracy and 1.0000 macro F1.

## Interpretation

The node features are already very separable, so graph smoothing does not improve the result. The value of the project is showing the mechanism of neighbor-based feature mixing.

## Conclusion

The project gives a simple explanation of GCN intuition. A real Cora + GCN experiment should be the next step.
