import numpy as np
import pandas as pd
from collections import defaultdict

# Load cleaned dataset
def load_cleaned_excel(file_name="cleaned_3d_points_3.xlsx"):
    df = pd.read_excel(file_name)
    return df.to_numpy()

# Compute distance between clusters (Single linkage will be baseline and Complete linkage will be for comparison)
def linkage_distance(clustA, clustB, data, method="single"):
    if method == "single":
        return np.min([np.linalg.norm(data[i] - data[j]) for i in clustA for j in clustB])
    elif method == "complete":
        return np.max([np.linalg.norm(data[i] - data[j]) for i in clustA for j in clustB])
    else:
        raise ValueError("Invalid linkage method")


# Run HAC clustering with specified linkage
def run_hac_custom_3d(data, k=3, method="single"):
    n = data.shape[0]
    clusters = {i: [i] for i in range(n)}

    while len(clusters) > k:
        cluster_keys = list(clusters.keys())
        min_dist = float('inf')
        to_merge = (None, None)

        for i in range(len(cluster_keys)):
            for j in range(i + 1, len(cluster_keys)):
                c1, c2 = cluster_keys[i], cluster_keys[j]
                dist = linkage_distance(clusters[c1], clusters[c2], data, method)
                if dist < min_dist:
                    min_dist = dist
                    to_merge = (c1, c2)

        c1, c2 = to_merge
        clusters[c1] += clusters[c2]
        del clusters[c2]

    labels = np.zeros(n, dtype=int)
    for label, cluster_id in enumerate(clusters):
        for idx in clusters[cluster_id]:
            labels[idx] = label

    return labels

# --- Main execution ---
if __name__ == "__main__":
    data = load_cleaned_excel("cleaned_3d_points_3.xlsx")

    # Get user input for k
    try:
        user_k = int(input("Enter number of clusters (k): "))
        if user_k < 1:
            raise ValueError
    except ValueError:
        print("Invalid input. Must be a positive integer.")
        exit(1)

    # Run Single Linkage HAC
    print("\nRunning HAC with single linkage...")
    labels_single = run_hac_custom_3d(data, k=user_k, method="single")
    print(f"First 10 labels (single): {labels_single[:10]}")

    # Run Complete Linkage HAC
    print("\nRunning HAC with complete linkage...")
    labels_complete = run_hac_custom_3d(data, k=user_k, method="complete")
    print(f"First 10 labels (complete): {labels_complete[:10]}")


# Saving Hierachical-alg labels (single and complete linkage) to a text file for silhouette comparison later
np.savetxt("labels_hac_single_3.txt", labels_single, fmt='%d')
np.savetxt("labels_hac_complete_3.txt", labels_complete, fmt='%d')
print("HAC labels saved to labels_hac_single_3.txt and labels_hac_complete_3.txt")
