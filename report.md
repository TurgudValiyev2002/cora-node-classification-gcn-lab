# One-Page Report: Real Cora Node Classification with GCN

## Motivation

We use the real Cora citation network and implement a true two-layer GCN for node classification.

## Dataset

The Cora dataset contains 2,708 papers, 5,429 citation edges, 1,433 bag-of-words features, and 7 topic classes. We used 216 training nodes, 996 validation nodes, and 1,496 test nodes.

## Method

We compared logistic regression on node features with a two-layer PyTorch GCN. The GCN uses normalized adjacency, hidden size 32, dropout 0.5, Adam optimizer, learning rate 0.01, weight decay 0.0005, and early stopping.

## Results

Feature-only logistic regression achieved 0.5842 accuracy and 0.5388 macro F1. The two-layer GCN achieved 0.8382 accuracy and 0.8191 macro F1.

## Interpretation

The graph structure clearly helps. The GCN improves because it combines each paper's features with citation-neighbor information.

## Conclusion

Project 17 is a real Cora GCN lab. The main conclusion is that citation structure improves node classification compared with features alone.
