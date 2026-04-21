"""
Semi-Supervised Clustering on Handwritten Digits
Author: Ali Ahson

Compares Label Spreading (semi-supervised) with KMeans (unsupervised)
on the sklearn digits dataset, simulating a real-world scenario where
only 20% of data is labelled.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.cluster import KMeans
from sklearn.semi_supervised import LabelSpreading
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# -----------------------------------------------------------------------------
# 1. Load and Preprocess
# -----------------------------------------------------------------------------

digits = load_digits()
X, y = digits.data, digits.target
X = StandardScaler().fit_transform(X)

# -----------------------------------------------------------------------------
# 2. Simulate Partial Labels (20% labelled)
# -----------------------------------------------------------------------------

rng = np.random.RandomState(42)
n_total   = len(y)
n_labeled = int(n_total * 0.2)
indices   = np.arange(n_total)
rng.shuffle(indices)

labeled_indices   = indices[:n_labeled]
unlabeled_indices = indices[n_labeled:]

# Mark unlabelled samples with -1 (sklearn convention)
y_partial = -1 * np.ones_like(y)
y_partial[labeled_indices] = y[labeled_indices]

# -----------------------------------------------------------------------------
# 3. Label Spreading (Semi-Supervised)
# -----------------------------------------------------------------------------

label_spread = LabelSpreading(kernel="knn", alpha=0.8)
label_spread.fit(X, y_partial)
y_pred_spread = label_spread.transduction_

accuracy = accuracy_score(y[unlabeled_indices], y_pred_spread[unlabeled_indices])
print(f"Label Spreading Accuracy on Unlabelled Data: {accuracy:.2f}")

# -----------------------------------------------------------------------------
# 4. KMeans (Unsupervised Baseline)
# -----------------------------------------------------------------------------

kmeans   = KMeans(n_clusters=10, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X)

# -----------------------------------------------------------------------------
# 5. Visualisation
# -----------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Sample digit image
axes[0].imshow(digits.images[0], cmap="gray")
axes[0].set_title(f"Sample Digit — True Label: {y[0]}")
axes[0].axis("off")

# Cluster distribution
axes[1].bar(range(10), np.bincount(clusters), color="steelblue", edgecolor="white")
axes[1].set_title("KMeans Cluster Distribution (k=10)")
axes[1].set_xlabel("Cluster")
axes[1].set_ylabel("Count")

plt.tight_layout()
plt.savefig("results/cluster_distribution.png", dpi=150)
plt.show()

# Elbow curve (WCSS vs K)
k_values = list(range(1, 11))
wcss_values = []
for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    wcss_values.append(km.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(k_values, wcss_values, marker="o", color="steelblue")
plt.title("Elbow Curve — WCSS vs Number of Clusters")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/elbow_curve.png", dpi=150)
plt.show()

# Must-Link vs Cannot-Link constraint illustration
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([1, 2], [1, 2], "go-", linewidth=2, markersize=8, label="Must-Link")
ax.plot([1, 2], [2, 1], "rx--", linewidth=2, markersize=8, label="Cannot-Link")
ax.set_title("Constraint Types in Semi-Supervised Clustering")
ax.set_xlim(0, 3)
ax.set_ylim(0, 3)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/constraints.png", dpi=150)
plt.show()

print("\nDone. Figures saved to results/")
