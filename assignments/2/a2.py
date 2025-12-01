import os
import sys
import time
import pandas as pd
import numpy as np
import pyarrow.feather as feather
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
from mpl_toolkits.mplot3d import Axes3D
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import scipy.cluster.hierarchy as hc
from scipy.cluster.hierarchy import dendrogram, fcluster


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.k_means.k_means import KMeansClustering
from models.gmm.gmm import GMM
from models.pca.pca import PCA
from models.knn.knn import KNN
from performance_measures.knn.metrics import Metrics

current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, '..', '..', 'data', 'interim', 'word-embeddings.csv')
df = pd.read_csv(csv_path, low_memory=False)


def convert_to_array(embedding_str):
    embedding_str = embedding_str.strip('[]')
    embedding_list = embedding_str.split()
    embedding_floats = list(map(float,embedding_list)) 
    return np.array(embedding_floats)

df['vit'] = df['vit'].apply(convert_to_array)
print(df.head())

vit_embeddings = np.vstack(df['vit'].values)
X = vit_embeddings

# K-means CLustering

#  3.1  -----------------  K-means class implemented 

kmeans = KMeansClustering(k=10)
kmeans.fit(X)
print("WCSS (training data):", kmeans.getCost(X))

#  3.2  ----------------- Elbow Method and kkmeans-1

def elbow_method(X, max_k):
    wcss = []
    for i in range(1, max_k + 1):
        kmeans = KMeansClustering(k=i)
        kmeans.fit(X)
        cost = kmeans.getCost(X)
        wcss.append(cost)
        print(f"Number of clusters (k={i}): WCSS = {cost:.2f}")
    
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, max_k + 1), wcss, 'ko-', markersize=6)
    plt.title('Elbow Method for Optimal k')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('WCSS')
    plt.show()

elbow_method(X, max_k=10)

kkmeans1 = 4
kmeans = KMeansClustering(k=kkmeans1)
kmeans.fit(X)

print("WCSS (training data):", kmeans.getCost(X))


# GMM

#  4.1  ---------------- GMM class Implemented

#  4.2  ---------------- optimal number of clusters,AiC,BiC


def compute_aic(gmm, X):
    n_samples, n_features = X.shape
    n_params = gmm.k * (n_features + 0.5 * n_features * (n_features + 1)) + gmm.k - 1
    log_likelihood = gmm.getLikelihood(X)
    aic = 2 * n_params - 2 * log_likelihood
    return aic

def compute_bic(gmm, X):
    n_samples, n_features = X.shape
    n_params = gmm.k * (n_features + 0.5 * n_features * (n_features + 1)) + gmm.k - 1
    log_likelihood = gmm.getLikelihood(X)
    bic = np.log(n_samples) * n_params - 2 * log_likelihood
    return bic

bic_values = []
aic_values = []
log_likelihoods = []
k_values = range(1,5)

for k in k_values:
    print(f"\nFitting GMM with {k} clusters")
    gmm = GMM(k=k)
    gmm.fit(X)
    log_likelihood = gmm.getLikelihood(X)
    log_likelihoods.append(log_likelihood)
    print(f"Log-Likelihood for k={k}: {log_likelihood}")
    
    bic_values.append(compute_bic(gmm, X))
    aic_values.append(compute_aic(gmm, X))

optimal_k_bic = k_values[np.argmin(bic_values)]
optimal_k_aic = k_values[np.argmin(aic_values)]

print(f"\nOptimal number of clusters based on BIC: {optimal_k_bic}")
print(f"Log-Likelihood for BIC-optimal k={optimal_k_bic}: {log_likelihoods[np.argmin(bic_values)]}")

print(f"\nOptimal number of clusters based on AIC: {optimal_k_aic}")
print(f"Log-Likelihood for AIC-optimal k={optimal_k_aic}: {log_likelihoods[np.argmin(aic_values)]}")

plt.figure(figsize=(10, 6))
plt.plot(k_values, aic_values, marker='o', linestyle='--', color='r', label='AIC')
plt.plot(k_values, bic_values, marker='o', linestyle='--', color='b', label='BIC')
plt.axvline(optimal_k_bic, color='blue', linestyle='--', label=f'Optimal BIC k={optimal_k_bic}')
plt.axvline(optimal_k_aic, color='red', linestyle='--', label=f'Optimal AIC k={optimal_k_aic}')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Information Criterion')
plt.title('BIC and AIC vs Number of Clusters')
plt.legend()
plt.grid(True)
plt.show()

kgmm1 = 1  
gmm = GMM(k=kgmm1)
gmm.fit(X)
log_likelihood = gmm.getLikelihood(X)
print(f"Log-Likelihood for optimal k={kgmm1}: {log_likelihood}")


# Using Sklearn aic and bic computaion

k_values = range(1, 11)
aic_values_sklearn = []
bic_values_sklearn = []

for k in k_values:
    gmm_sklearn = GaussianMixture(n_components=k, covariance_type='full', random_state=0)
    gmm_sklearn.fit(X)
    aic_values_sklearn.append(gmm_sklearn.aic(X))
    bic_values_sklearn.append(gmm_sklearn.bic(X))

optimal_k_aic_sklearn = k_values[np.argmin(aic_values_sklearn)]
optimal_k_bic_sklearn = k_values[np.argmin(bic_values_sklearn)]

print(f"Optimal number of clusters based on AIC (sklearn): {optimal_k_aic_sklearn}")
print(f"Optimal number of clusters based on BIC (sklearn): {optimal_k_bic_sklearn}")

# Plot AIC and BIC values for sklearn
plt.figure(figsize=(10, 6))
plt.plot(k_values, aic_values_sklearn, marker='o', linestyle='--', color='r', label='AIC (sklearn)')
plt.plot(k_values, bic_values_sklearn, marker='o', linestyle='--', color='b', label='BIC (sklearn)')
plt.scatter(optimal_k_aic_sklearn, min(aic_values_sklearn), color='r', s=100, edgecolor='k', zorder=5)
plt.scatter(optimal_k_bic_sklearn, min(bic_values_sklearn), color='b', s=100, edgecolor='k', zorder=5)
plt.title('AIC and BIC for Different Numbers of Clusters (sklearn)')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Criterion Value')
plt.xticks(k_values)
plt.legend()
plt.grid(True)
plt.show()

# PCA

#  5.1 ----------------------  PCA class Implemented

#  5.2 ---------------------- DImentionality Reduction

pca_2d = PCA(n_components=2)
pca_2d.fit(X)
X_2d = pca_2d.transform(X)

pca_3d = PCA(n_components=3)
pca_3d.fit(X)

X_3d = pca_3d.transform(X)

print('\n')
print("Check PCA for 2D:", pca_2d.checkPCA(X))
print("Check PCA for 3D:", pca_3d.checkPCA(X))

X_reconstructed_2d = pca_2d.inverse_transform(X_2d)
X_reconstructed_3d = pca_3d.inverse_transform(X_3d)

error_2d = pca_2d.reconstruction_error(X, X_reconstructed_2d)
error_3d = pca_3d.reconstruction_error(X, X_reconstructed_3d)

print(f"Reconstruction Error (2D PCA): {error_2d}")
print(f"Reconstruction Error (3D PCA): {error_3d}")

plt.figure(figsize=(8,6))
plt.scatter(X_2d[:, 0], X_2d[:, 1], c='blue', marker='o')
plt.title('2D PCA')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid(True)
plt.show()

fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_3d[:, 0], X_3d[:, 1], X_3d[:, 2], c='black', marker='o')
ax.set_title('3D PCA')
ax.set_xlabel('Principal Component 1')
ax.set_ylabel('Principal Component 2')
ax.set_zlabel('Principal Component 3')
plt.show()


# 5.3 ------------------- Data Analysis in Report

# PCA + Clustering

# 6.1 ------------------- K means Clustering on 2d

k2 =3
kmeans = KMeansClustering(k=k2,max_iter=100)
kmeans.fit(X_2d)

print('\n')
print("Centroids:\n", kmeans.centroids)
print("Cluster Labels:\n", kmeans.labels)

plt.scatter(X_2d[:, 0], X_2d[:, 1], c=kmeans.labels)
plt.scatter(kmeans.centroids[:, 0], kmeans.centroids[:, 1], color='red', marker='x')  # Mark centroids
plt.title(f"K-means Clustering with k2={k2}")
plt.show()

# 6.2 ------------------- PCA + Kmeans Clustering

pca_full = PCA(n_components=20) 
pca_full.fit(X)

explained_variance = pca_full.get_eigenvalues()

explained_variance_ratio = explained_variance/np.sum(explained_variance)

plt.figure(figsize=(8, 6))
plt.plot(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio, marker='o')
plt.title('Scree Plot')
plt.xlabel('Number of Components')
plt.ylabel('Explained Variance Ratio')
plt.grid(True)
plt.show()

optimal_num_dimensions = 5
pca_optimal = PCA(n_components=optimal_num_dimensions)
pca_optimal.fit(X)

reduced_data = pca_optimal.transform(X)

costs = []
k_values = range(1,10)
for k in k_values:
    kmeans = KMeansClustering(k=k)
    kmeans.fit(reduced_data)
    costs.append(kmeans.getCost(reduced_data))

plt.plot(k_values, costs, marker='o')
plt.title('Elbow Method for K-Means Clustering')
plt.xlabel('Number of Clusters')
plt.ylabel('Cost (Inertia)')
plt.grid(True)
plt.show()

kkmeans3 = 6
kmeans_final = KMeansClustering(k=kkmeans3)
kmeans_final.fit(reduced_data)

print("WCSS (training data):", kmeans.getCost(reduced_data))
print("Centroids:\n", kmeans_final.centroids)
print("Cluster Labels:\n", kmeans_final.labels)
print('\n')


# 6.3 ------------------- Gmm clustering on 2d data

gmm = GMM(k=k2)
gmm.fit(X_2d)

print(f"Log-Likelihood for GMM with k2={k2}: {gmm.getLikelihood(X_2d)}")
print('\n')
labels = np.argmax(gmm.e_step(X_2d), axis=1)
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels)
plt.title(f"GMM Clustering with k2={k2}")
plt.show()

# 6.4 -------------------- PCA+ GMMs-> aic ,bic plots ,kgmm3

bic_values = []
aic_values = []
log_likelihoods = []
k_values = range(1, 10)

for k in k_values:
    gmm = GMM(k=k)
    gmm.fit(reduced_data)
    log_likelihoods.append(gmm.getLikelihood(reduced_data))
    bic_values.append(compute_bic(gmm, reduced_data))
    aic_values.append(compute_aic(gmm, reduced_data))
    
kgmm3_bic = k_values[np.argmin(bic_values)]
kgmm3_aic = k_values[np.argmin(aic_values)]
print(f"Optimal number of clusters based on BIC: {kgmm3_bic}")
print(f"Optimal number of clusters based on AIC: {kgmm3_aic}")

plt.figure(figsize=(10, 6))
plt.plot(k_values, aic_values, marker='o', linestyle='--', color='r', label='AIC')
plt.plot(k_values, bic_values, marker='o', linestyle='--', color='b', label='BIC')
plt.axvline(optimal_k_bic, color='blue', linestyle='--', label=f'Optimal BIC k={optimal_k_bic}')
plt.axvline(optimal_k_aic, color='red', linestyle='--', label=f'Optimal AIC k={optimal_k_aic}')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Information Criterion')
plt.title('BIC and AIC vs Number of Clusters')
plt.legend()
plt.grid(True)
plt.show()


kgmm3 = GMM(k=kgmm3_aic) 
kgmm3.fit(reduced_data)

print(f"Log-Likelihood for GMM with kgmm3={kgmm3_bic}: {kgmm3.getLikelihood(reduced_data)}")
print('\n')

# Cluster Analysis

#  7.1 ------------------------ Kmeans CLuster Analysis

kkmeans1 = 4
k2 = 3
kkmeans3 = 6

cluster_results = {}
kmeans_kkmeans1 = KMeansClustering(k=kkmeans1)
kmeans_kkmeans1.fit(reduced_data)
cluster_results['kkmeans1'] = kmeans_kkmeans1

kmeans_k2 = KMeansClustering(k=k2)
kmeans_k2.fit(reduced_data)
cluster_results['k2'] = kmeans_k2

kmeans_kkmeans3 = KMeansClustering(k=kkmeans3)
kmeans_kkmeans3.fit(reduced_data)
cluster_results['kkmeans3'] = kmeans_kkmeans3

for label, kmeans in cluster_results.items():
    silhouette_avg = silhouette_score(reduced_data, kmeans.labels)
    print(f'Silhouette Score for k={label}: {silhouette_avg:.4f}')

k_values = [3,4,6]
wcss_values = []
silhouette_scores = []

for k in k_values:
    kmeans = KMeansClustering(k=k)
    kmeans.fit(reduced_data)

    wcss = 0
    for i in range(len(reduced_data)):
        centroid = kmeans.centroids[kmeans.labels[i]]  
        wcss += np.sum((reduced_data[i]-centroid)**2) 
    
    wcss_values.append(wcss)
    silhouette_avg = silhouette_score(reduced_data, kmeans.labels)
    silhouette_scores.append(silhouette_avg)

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(k_values, wcss_values, marker='o', linestyle='--', color='b')
plt.title('WCSS vs k')
plt.xlabel('Number of clusters (k)')
plt.ylabel('WCSS')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(k_values, silhouette_scores, marker='o', linestyle='--', color='g')
plt.title('Silhouette Score vs k')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Silhouette Score')
plt.grid(True)

plt.tight_layout()
plt.show()

for i, k in enumerate(k_values):
    print(f'For k={k}: WCSS = {wcss_values[i]:.4f}, Silhouette Score = {silhouette_scores[i]:.4f}')

print('\n')

#  7.2 ,7.3------------------------- GMM cluster analysis,SIlhoutte score

import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

cluster_values = {
    "kgmm1": 1,
    "k2": 3,
    "kgmm3": 1
}

log_likelihoods = []

for label, k in cluster_values.items():
    gmm = GaussianMixture(n_components=k, random_state=42)
    gmm.fit(reduced_data)
    
    log_likelihood = gmm.score(reduced_data) * reduced_data.shape[0]  # Total log-likelihood for the dataset
    log_likelihoods.append(log_likelihood)
    
    print(f"Log-Likelihood for {label} (k={k}): {log_likelihood:.4f}")

plt.figure(figsize=(8, 6))
k_values = [cluster_values[key] for key in cluster_values]  # Extract k values from the dictionary
plt.plot(k_values, log_likelihoods, marker='o', linestyle='--', color='g')
plt.title('Log-Likelihood vs Number of Clusters (k)')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Log-Likelihood')
plt.grid(True)
plt.show()


# Hirearchical Clustering 

# 8.1-------------------------- plotting dendograms

pca = PCA(n_components=2)
pca.fit(X)
X_2d = pca.transform(X)

def plot_dendrogram(X, method, metric='euclidean'):
    if method == 'ward' and metric != 'euclidean':
        print(f"Skipping {method} linkage with {metric} distance (incompatible combination).")
        return None
    Z = hc.linkage(X, method=method, metric=metric)
    plt.figure(figsize=(20,6))
    dendrogram(Z)
    plt.title(f'Dendrogram ({method} linkage, {metric} distance)')
    plt.xlabel('Sample Index')
    plt.ylabel('Distance')
    plt.show()
    return Z

linkage_methods = ['single', 'complete','average','ward']
metrics = ['euclidean', 'cityblock']

for method in linkage_methods:
    for metric in metrics:
        Z = plot_dendrogram(X, method=method, metric=metric)
        if Z is not None:
            print(f"Dendrogram plotted for {method} linkage with {metric} distance.")

best_linkage_method = 'ward'
Z = hc.linkage(X, method=best_linkage_method, metric='euclidean')



# 8.2 ----------------------------- different metrics and finding best

kbest1 = 6  
kbest2 = 3 

def plot_clusters(X_2d, labels, title, ax):
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='viridis', s=50)
    ax.set_title(title)
    ax.set_xlabel('First Principal Component')
    ax.set_ylabel('Second Principal Component')
    return scatter

clusters_kbest1 = fcluster(Z, t=kbest1, criterion='maxclust')
clusters_kbest2 = fcluster(Z, t=kbest2, criterion='maxclust')

kmeans = KMeansClustering(k=kbest1, max_iter=100)
kmeans.fit(X)
kmeans_labels = kmeans.predict(X)

gmm = GMM(k=kbest2, max_iter=100)
gmm.fit(X)
gmm_labels = np.argmax(np.exp(gmm.e_step(X)), axis=1)

fig, axs = plt.subplots(2, 2, figsize=(10,6))

plot_clusters(X_2d, clusters_kbest1, f'Hierarchical Clustering (k={kbest1})', axs[0, 0])
plot_clusters(X_2d, clusters_kbest2, f'Hierarchical Clustering (k={kbest2})', axs[0, 1])
plot_clusters(X_2d, kmeans_labels, f'K-Means Clustering (k={kbest1})', axs[1, 0])
plot_clusters(X_2d, gmm_labels, f'GMM Clustering (k={kbest2})', axs[1, 1])
plt.tight_layout()
plt.show()

silhouette_hc_kbest1 = silhouette_score(X, clusters_kbest1)
silhouette_hc_kbest2 = silhouette_score(X, clusters_kbest2)
silhouette_kmeans = silhouette_score(X, kmeans_labels)
silhouette_gmm = silhouette_score(X, gmm_labels)

print('\n')
print(f"Silhouette Score for Hierarchical Clustering (kbest1={kbest1}): {silhouette_hc_kbest1:.4f}")
print(f"Silhouette Score for Hierarchical Clustering (kbest2={kbest2}): {silhouette_hc_kbest2:.4f}")
print('\n')
print(f"Silhouette Score for K-Means (k={kbest1}): {silhouette_kmeans:.4f}")
print(f"Silhouette Score for GMM (k={kbest2}): {silhouette_gmm:.4f}")


def analyze_cluster_sizes(labels, method_name):
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\n{method_name} Cluster Sizes:")
    for cluster, count in zip(unique, counts):
        print(f"  Cluster {cluster}: {count} samples")

analyze_cluster_sizes(clusters_kbest1, f'Hierarchical Clustering (k={kbest1})')
analyze_cluster_sizes(clusters_kbest2, f'Hierarchical Clustering (k={kbest2})')
analyze_cluster_sizes(kmeans_labels, f'K-Means Clustering (k={kbest1})')
analyze_cluster_sizes(gmm_labels, f'GMM Clustering (k={kbest2})')


# Nearest Neighbour Search

#  9.1 ---------------------- PCA+KNN
#  9.2 ---------------------- Evaluation

new_csv_path = os.path.join(current_dir, '..', '..', 'data', 'interim', 'new_spotify.csv')
dff = pd.read_csv(new_csv_path, low_memory=False)

def shuffle_split(X, Y, training=0.8, testing=0.1):
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X, Y = X[indices], Y[indices]

    train_sz = int(len(X) * training)
    test_sz = int(len(X) * testing)
    
    X_train, X_test = X[:train_sz], X[train_sz:train_sz+test_sz]
    y_train, y_test = Y[:train_sz], Y[train_sz:train_sz+test_sz]
    X_val, y_val = X[train_sz+test_sz:], Y[train_sz+test_sz:]
    
    return X_train, X_test, X_val, y_train, y_test, y_val


def frequency_encoding(dff, column):
    frequency = dff[column].value_counts()
    dff[column] = dff[column].map(frequency)
    return dff

df_encoded = dff.copy()
categorical_columns = dff.select_dtypes(include=[object]).columns

for col in categorical_columns:
    df_encoded = frequency_encoding(df_encoded, col)

numeric_columns = df_encoded.select_dtypes(include=[np.number]).columns.tolist()
if 'track_genre' in numeric_columns:
    numeric_columns.remove('track_genre')
    
X = df_encoded[numeric_columns].values
y = df_encoded['track_genre'].values

X_train, X_test, X_val, y_train, y_test, y_val = shuffle_split(X, y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

pca_full = PCA(n_components=X_train_scaled.shape[1])
pca_full.fit(X_train_scaled)

plt.figure(figsize=(10, 6))
plt.plot(range(1, len(pca_full.get_eigenvalues()) + 1), pca_full.get_eigenvalues(), 'bo-')
plt.xlabel('Principal Component')
plt.ylabel('Eigenvalue')
plt.title('Scree Plot')
plt.tight_layout()
plt.show()



optimal_dims = 4
pca = PCA(n_components=optimal_dims)
pca.fit(X_train_scaled)

X_train_pca = pca.transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

knn = KNN(k=25, distance_metric='manhattan')
knn.fit(X_train_pca, y_train)

start_time = time.time()
y_pred = knn.predict(X_test_pca)
end_time = time.time()
inference_time_pca = end_time - start_time

metrics = Metrics(y_test, y_pred)
accuracy = metrics.accuracy()
precision = metrics.precision()
recall = metrics.recall()
f1 = metrics.f1_score()

print(f"PCA + KNN Results:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"Inference Time: {inference_time_pca:.4f} seconds")

knn_original = KNN(k=25, distance_metric='manhattan')
knn_original.fit(X_train_scaled, y_train)

start_time = time.time()
y_pred_original = knn_original.predict(X_test_scaled)
end_time = time.time()
inference_time_original = end_time - start_time

metrics_original = Metrics(y_test, y_pred_original)
accuracy_original = metrics_original.accuracy()
precision_original = metrics_original.precision()
recall_original = metrics_original.recall()
f1_original = metrics_original.f1_score()

print(f"\nOriginal Dataset Results:")
print(f"Accuracy: {accuracy_original:.4f}")
print(f"Precision: {precision_original:.4f}")
print(f"Recall: {recall_original:.4f}")
print(f"F1 Score: {f1_original:.4f}")
print(f"Inference Time: {inference_time_original:.4f} seconds")

plt.figure(figsize=(8, 6))
plt.bar(['Original Dataset', 'PCA Reduced Dataset'], [inference_time_original, inference_time_pca])
plt.ylabel('Inference Time (seconds)')
plt.title('KNN Inference Time Comparison')
plt.show()