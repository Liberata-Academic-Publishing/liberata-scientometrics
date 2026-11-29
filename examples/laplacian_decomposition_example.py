"""
In this example, we generate synthetic data with the generating functions and run
spectral graph metrics on the shares graph.
"""

import numpy as np
import matplotlib.pyplot as plt

from liberata_metrics.generators import (
    generate_references_matrix,
    generate_shares_matrix,
)

from liberata_metrics.metrics.graph import (
    get_shares_laplacian_spectrum,
    get_shares_fiedler_value,
    get_shares_connected_components,
    get_shares_clusters,
)


#Use the function to generate reference data
references, manuscript_ids, manuscript_index_map, upload_dates, manuscript_meta_df, \
    primary_memberships, all_memberships, topic_index_map = generate_references_matrix(
        num_manuscripts=50,
        citation_density=0.08,
        seed=42,
    )

#Now we generate a shares matrix
shares, contributor_ids, contributor_index_map = generate_shares_matrix(
    manuscript_ids=manuscript_ids,
    manuscript_index_map=manuscript_index_map,
    num_contributors=10,
    avg_contributors_per_man=3,
    std_contributors_per_man=1,
    contributor_shares_dist="dirichlet",
    seed=42,
)

M = references.shape[0]
C = (shares.shape[1] - M) // 3
print(f"Shares matrix shape : {shares.shape}  (M={M}, 3C={3 * C})")


k = 8
eigenvalues, eigenvectors = get_shares_laplacian_spectrum(shares, k=k, normalised=False)

print("Spectral graph metrics")
print(f"k smallest eigenvalues       : {np.array2string(eigenvalues, precision=4)}")
print(f"Fiedler value (lambda_2)     : {get_shares_fiedler_value(shares):.6f}")
print(f"Connected components (~0 ev) : {get_shares_connected_components(shares, k=k)}")


#Cluster the nodes via spectral k-means on the smallest eigenvectors
n_clusters = 4
labels = get_shares_clusters(shares, n_clusters=n_clusters, seed=42)
print(f"Cluster sizes                : {np.bincount(labels)}")


#Build a 2D spectral embedding from the 2nd and 3rd smallest eigenvectors
embedding = eigenvectors[:, 1:3]


#Visualize the spectrum and the spectral embedding
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(np.arange(1, k + 1), eigenvalues, marker="o")
axes[0].axhline(0.0, color="grey", linestyle=":", linewidth=1)
axes[0].set_title("Laplacian spectrum")
axes[0].set_xlabel("index (for k smallest)")
axes[0].set_ylabel("eigenvalue")

axes[1].scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap="tab10", s=55)
axes[1].set_title(f"Spectral embedding, {n_clusters} clusters")
axes[1].set_xlabel("eigenvector 2")
axes[1].set_ylabel("eigenvector 3")

plt.tight_layout()
plt.show()