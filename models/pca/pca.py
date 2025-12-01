import numpy as np

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None
        self.eigenvalues = None

    def fit(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X-self.mean
        cov_matrix = np.cov(X_centered,rowvar=False)

        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        sorted_indices = np.argsort(eigenvalues)[::-1]
        self.eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]

        self.components = eigenvectors[:, :self.n_components]

    def transform(self, X):
        X_centered = X -self.mean
        return np.dot(X_centered,self.components)

    def inverse_transform(self, X_reduced):
        return np.dot(X_reduced,self.components.T) + self.mean

    def checkPCA(self, X):
        transformed_data = self.transform(X)
        return transformed_data.shape[1] == self.n_components

    def get_eigenvalues(self):
        return self.eigenvalues[:self.n_components]

    def reconstruction_error(self, X_original, X_reconstructed):
        return np.mean((X_original - X_reconstructed) ** 2)

