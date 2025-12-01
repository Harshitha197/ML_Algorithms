import numpy as np
from collections import Counter


class KNN:
    def __init__(self,k, distance_metric):
        self.k = k
        self.distance_metric = distance_metric
    
    def get_k(self):
        return self.k

    def set_k(self, k):
        self.k = k

    def get_distance_metric(self):
        return self.distance_metric

    def set_distance_metric(self, distance_metric):
        self.distance_metric = distance_metric

    def fit(self, X_train, y_train):
        self.X_train = X_train.astype(np.float32)  # Use float32 for memory efficiency
        self.y_train = y_train.flatten()  # Ensure y_train is 1D
    
    def predict(self, X_test):
        X_test = X_test.astype(np.float32)
        predictions = np.array([self._predict(x) for x in X_test])
        return predictions
    
    def _calculate_distances(self, x):
        if self.distance_metric == 'euclidean':
            return np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
        elif self.distance_metric == 'manhattan':
            return np.sum(np.abs(self.X_train - x), axis=1)
        else:
            raise ValueError("Unsupported distance metric")

    def _predict(self, x):
        distances = self._calculate_distances(x)
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = self.y_train[k_indices]
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]
    
    # def accuracy(self, X_val, y_val):
    #     y_pred = self.predict(X_val)
    #     return np.mean(y_pred == y_val.flatten())



class Metrics:
    def __init__(self, y_true, y_pred):
        self.y_true = y_true
        self.y_pred = y_pred
        self.classes = np.unique(y_true)

    def accuracy(self):
        correct = np.sum(self.y_true == self.y_pred)
        return correct / len(self.y_true)

    def precision(self):
        precisions = []
        for cls in self.classes:
            tp = np.sum((self.y_true == cls) & (self.y_pred == cls))
            fp = np.sum((self.y_true != cls) & (self.y_pred == cls))
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            precisions.append(precision)
        return np.mean(precisions)

    def recall(self):
        recalls = []
        for cls in self.classes:
            tp = np.sum((self.y_true == cls) & (self.y_pred == cls))
            fn = np.sum((self.y_true == cls) & (self.y_pred != cls))
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            recalls.append(recall)
        return np.mean(recalls)

    def f1_score(self, average='macro'):
        if average == 'macro':
            f1_scores = []
            for cls in self.classes:
                precision = self.precision_for_class(cls)
                recall = self.recall_for_class(cls)
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                f1_scores.append(f1)
            return np.mean(f1_scores)
        elif average == 'micro':
            tp = np.sum((self.y_true == self.y_pred) & (self.y_true == self.y_pred))
            fp = np.sum((self.y_true != self.y_pred) & (self.y_pred != self.y_true))
            fn = np.sum((self.y_true != self.y_pred) & (self.y_true == self.y_true))
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    def precision_for_class(self, cls):
        tp = np.sum((self.y_true == cls) & (self.y_pred == cls))
        fp = np.sum((self.y_true != cls) & (self.y_pred == cls))
        return tp / (tp + fp) if (tp + fp) > 0 else 0

    def recall_for_class(self, cls):
        tp = np.sum((self.y_true == cls) & (self.y_pred == cls))
        fn = np.sum((self.y_true == cls) & (self.y_pred != cls))
        return tp / (tp + fn) if (tp + fn) > 0 else 0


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



