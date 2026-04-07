import numpy as np
import pandas as pd

# Load cleaned dataset from Excel
def load_cleaned_excel(file_name="cleaned_3d_points_3.xlsx"):
    df = pd.read_excel(file_name)
    return df.to_numpy()

# Run basic K-Means on 3D data
def run_kmeans_custom_3d(data, k=3, max_iters=100, seed=123):
    np.random.seed(seed)
    n_points, dim = data.shape

    # Init k random centers
    init_idxs = np.random.choice(n_points, size=k, replace=False)
    centers = data[init_idxs]

    for _ in range(max_iters):
        # Assign points to nearest center
        d_matrix = np.linalg.norm(data[:, np.newaxis] - centers, axis=2)
        cluster_labels = np.argmin(d_matrix, axis=1)

        # Recompute centers
        new_centers = np.array([
            data[cluster_labels == i].mean(axis=0) if np.any(cluster_labels == i) else centers[i]
            for i in range(k)
        ])

        if np.allclose(new_centers, centers):
            break
        centers = new_centers

    return cluster_labels, centers

# --- Main execution ---
if __name__ == "__main__":
    # Load the cleaned data
    points_set_S_prime = load_cleaned_excel("cleaned_3d_points_3.xlsx")

    # Prompt user for number of clusters
    try:
        user_k = int(input("Enter the number of clusters (k): "))
        if user_k < 1:
            raise ValueError
    except ValueError:
        print("Invalid input. Please enter a positive integer.")
        exit(1)

    # Run K-Means using user input
    labels_kmeans, centroids_kmeans = run_kmeans_custom_3d(points_set_S_prime, k=user_k)

    print(f"\nCluster centers:\n{centroids_kmeans}")
    print(f"Cluster labels (first 10 points): {labels_kmeans[:10]}")


#saving k-means labels to a text file for silhoutte comp later
np.savetxt("labels_kmeans_3.txt", labels_kmeans, fmt='%d')
print("K-Means labels saved to labels_kmeans_3.txt")

