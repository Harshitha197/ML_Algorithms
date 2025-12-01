import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class KDE:
    def __init__(self, bandwidth=1.0, kernel='gaussian'):
        self.bandwidth = bandwidth
        self.kernel = kernel.lower()
        self.supported_kernels = ['gaussian', 'box', 'triangular']
        
        if self.kernel not in self.supported_kernels:
            raise ValueError(f"Kernel must be one of {self.supported_kernels}")
    
    def kernel_function(self, x):
        if self.kernel == 'gaussian':
            return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)
        elif self.kernel == 'box':
            return np.where(np.abs(x) <= 1, 0.5, 0)
        elif self.kernel == 'triangular':
            return np.where(np.abs(x) <= 1, 1 - np.abs(x), 0)
    
    def fit(self, X):
        self.X_train = X
        self.n_samples, self.n_features = X.shape
        return self
    
    def predict(self, X):
        densities = np.zeros(len(X))
        for i in range(len(X)):
            distances = np.linalg.norm(self.X_train - X[i], axis=1) / self.bandwidth
            kernel_values = self.kernel_function(distances)
            densities[i] = np.mean(kernel_values) / (self.bandwidth ** self.n_features)
        return densities
    
    def visualize(self, X, plot_type='2D'):
        if self.n_features != 2:
            raise ValueError("Visualization is only supported for 2D data")
            
        xx, yy = np.mgrid[X[:, 0].min():X[:, 0].max():100j,
                          X[:, 1].min():X[:, 1].max():100j]
        grid_points = np.column_stack((xx.ravel(), yy.ravel()))
        
        Z = self.predict(grid_points)
        Z = Z.reshape(xx.shape)
        
        if plot_type == '2D':
            plt.contourf(xx, yy, Z, levels=20, cmap='plasma')
            plt.scatter(self.X_train[:, 0], self.X_train[:, 1], c='black', alpha=0.6, s=1)
            plt.colorbar(label='Density')
            plt.title(f'KDE with {self.kernel} kernel (2D)')
            plt.show()
        
        elif plot_type == '3D':
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            ax.plot_surface(xx, yy, Z, cmap='plasma', alpha=1.0)
            ax.scatter(self.X_train[:, 0], self.X_train[:, 1], np.zeros_like(self.X_train[:, 1]), c='red', alpha=0.3, s=1)
            ax.set_zlabel('Density')
            ax.set_title(f'KDE with {self.kernel} kernel (3D)')
            plt.show()
        else:
            raise ValueError("plot_type must be either '2D' or '3D'")
