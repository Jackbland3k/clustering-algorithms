import numpy as np
import pandas as pd

# LoadS cleaned data 
def load_cleaned_excel(file_name="cleaned_3d_points_3.xlsx"):
    df = pd.read_excel(file_name)
    return df.to_numpy()

# Silhouette Score function
def silhouette_score_custom(data, labels):
    n = data.shape[0]
    unique_labels = np.unique(labels)
    score_sum = 0

    for i in range(n):
        same_cluster = data[labels == labels[i]]
        other_clusters = [data[labels == l] for l in unique_labels if l != labels[i]]

        if len(same_cluster) > 1:
            a = np.mean([np.linalg.norm(data[i] - pt) for pt in same_cluster if not np.array_equal(pt, data[i])])
        else:
            a = 0

        b = np.min([
            np.mean([np.linalg.norm(data[i] - pt) for pt in cluster])
            for cluster in other_clusters
        ])

        score = (b - a) / max(a, b) if max(a, b) != 0 else 0
        score_sum += score

    return score_sum / n


#Load data & labels
points_set_S_prime = load_cleaned_excel("cleaned_3d_points_3.xlsx")


# Example only — change to _1,_2,_3 at the end
labels_kmeans = np.loadtxt("labels_kmeans_3.txt", dtype=int)
labels_single = np.loadtxt("labels_hac_single_3.txt", dtype=int)
labels_complete = np.loadtxt("labels_hac_complete_3.txt", dtype=int)


#Calculate & Print Scores
score_kmeans = silhouette_score_custom(points_set_S_prime, labels_kmeans)
score_hac_single = silhouette_score_custom(points_set_S_prime, labels_single)
score_hac_complete = silhouette_score_custom(points_set_S_prime, labels_complete)

print(f"\nSilhouette Score - KMeans: {score_kmeans:.4f}")
print(f"Silhouette Score - HAC (Single): {score_hac_single:.4f}")
print(f"Silhouette Score - HAC (Complete): {score_hac_complete:.4f}")
