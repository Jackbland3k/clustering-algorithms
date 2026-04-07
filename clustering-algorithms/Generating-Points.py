import numpy as np
import pandas as pd
#Needs pip install openpyxl


# Generates 500 3D points with values in range [0, 100] (Set S1 uses seed=42, Set S2 uses seed=40, Set S3 uses seed=38)
def gen_unique_3d_dataset(num_pts=500, seed=38):
    np.random.seed(seed)
    return np.random.uniform(0, 100, size=(num_pts, 3))


# Computes Euclidean distances
def pairwise_euclid_dist(mat):
    n = mat.shape[0]
    dists = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = np.linalg.norm(mat[i] - mat[j])
            dists[i, j] = d
            dists[j, i] = d
    return dists


# Finds outliers based on distance threshold
def find_outliers_by_mean_dist(data, threshold_factor=2.0):
    d_matrix = pairwise_euclid_dist(data)
    avg_dists = np.mean(d_matrix, axis=1)
    threshold = np.mean(avg_dists) + threshold_factor * np.std(avg_dists)
    outlier_mask = avg_dists > threshold
    return np.where(outlier_mask)[0]  # indices of outliers


# Remove outliers from dataset
def remove_outliers(data, outlier_idxs):
    return np.delete(data, outlier_idxs, axis=0)


# Export final cleaned dataset to Excel
def export_cleaned_points_to_excel(cleaned_data, file_name="cleaned_3d_points_3.xlsx"): #change name of file every time you want to generate new points
    df = pd.DataFrame(cleaned_data, columns=["X", "Y", "Z"])
    df.to_excel(file_name, index=False)
    print(f"Cleaned data exported to: {file_name}")


# Run Generating the points
points_set_S = gen_unique_3d_dataset()
outlier_indices = find_outliers_by_mean_dist(points_set_S)
if len(outlier_indices) == 0:
    print("No outliers found.")
else:
    print(f"Outliers found: {len(outlier_indices)}")
    print(f"Indices of outliers: {outlier_indices}")

points_set_S_prime = remove_outliers(points_set_S, outlier_indices)
print(f"Original set size: {points_set_S.shape[0]}, After removing outliers: {points_set_S_prime.shape[0]}")


#Exports set S to a Excel file
export_cleaned_points_to_excel(points_set_S_prime)

