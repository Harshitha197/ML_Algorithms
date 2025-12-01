import numpy as np

class PcaAutoencoder:
    def __init__(self, n_components):
        self.n_components = n_components
        self.mean_ = None
        self.eigenvectors_ = None
        self.eigenvalues_ = None

    def fit(self, X):
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        covariance_matrix = np.cov(X_centered, rowvar=False)

        self.eigenvalues_, self.eigenvectors_ = np.linalg.eigh(covariance_matrix)
        sorted_indices = np.argsort(self.eigenvalues_)[::-1]
        self.eigenvalues_ = self.eigenvalues_[sorted_indices]
        self.eigenvectors_ = self.eigenvectors_[:, sorted_indices]

        self.eigenvectors_ = self.eigenvectors_[:, :self.n_components]

    def encode(self, X):
        X_centered = X - self.mean_
        return np.dot(X_centered, self.eigenvectors_)

    def forward(self, X):
        encoded = self.encode(X)
        reconstructed = np.dot(encoded, self.eigenvectors_.T) + self.mean_
        return reconstructed

    def reconstruction_error(self, X):
        reconstructed_X = self.forward(X)
        mse = np.mean((X - reconstructed_X) ** 2)
        return mse

