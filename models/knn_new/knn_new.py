class KNN:
    def __init__(self, k, distance_metric):
        self.k = k
        self.distance_metric = distance_metric
    
    def fit(self, X_train, y_train):
        self.X_train = X_train.astype(np.float32)  # Use float32 for memory efficiency
        self.y_train = y_train.to_numpy()  # Convert to NumPy array
    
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
    
    def accuracy(self, X_val, y_val):
        y_pred = self.predict(X_val)
        return np.mean(y_pred == y_val)