import numpy as np

class KMeansClustering:
    def __init__(self, k, max_iter=100):
        self.k = k
        self.max_iter = max_iter
        self.centroids = None
        self.labels = None

    def fit(self, X):
        random_indices = np.random.choice(X.shape[0], self.k, replace=False)
        self.centroids = X[random_indices]

        for i in range(self.max_iter):
            self.labels = self.assign_clusters(X)
            new_centroids = np.array([X[self.labels == j].mean(axis=0) for j in range(self.k)])

            if np.all(new_centroids == self.centroids):
                break
            self.centroids = new_centroids

    def assign_clusters(self, X):
        distances = np.zeros((X.shape[0], self.k))
        for i, centroid in enumerate(self.centroids):
            distances[:, i] = np.linalg.norm(X - centroid, axis=1)
        return np.argmin(distances, axis=1)

    def predict(self, X):
        distances = np.zeros((X.shape[0], self.k))
        for i,centroid in enumerate(self.centroids):
            distances[:, i] = np.linalg.norm(X - centroid, axis=1)
        return np.argmin(distances, axis=1)

    def getCost(self, X):
        cost = 0
        for i, centroid in enumerate(self.centroids):
            points = X[self.labels ==i]
            cost = cost+np.sum((points - centroid)**2)
        return cost
