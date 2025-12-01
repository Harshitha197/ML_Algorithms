class MLPRegressor:
    def __init__(self, learning_rate=0.001, activation_function='relu', optimizer='sgd', hidden_layers=[64, 32], epochs=500, batch_size=32, tolerance=1e-5, patience=50):
        self.learning_rate = learning_rate
        self.activation_function = activation_function
        self.optimizer = optimizer
        self.hidden_layers = hidden_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.tolerance = tolerance
        self.patience = patience
        self.weights = []
        self.biases = []
        self.loss_history = []
        self.best_loss = float('inf')
        self.best_weights = []
        self.best_biases = []
        self.early_stopping_epoch = 0

    def _initialize_parameters(self, input_size, output_size):
        layer_sizes = [input_size] + self.hidden_layers + [output_size]
        for i in range(1, len(layer_sizes)):
            self.weights.append(np.random.randn(layer_sizes[i-1], layer_sizes[i]) * np.sqrt(2. / layer_sizes[i-1]))
            self.biases.append(np.zeros((1, layer_sizes[i])))

    def _activation(self, z):
        if self.activation_function == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(z, -709, 709)))
        elif self.activation_function == 'tanh':
            return np.tanh(z)
        elif self.activation_function == 'relu':
            return np.maximum(0, z)
        else:
            return z

    def _activation_derivative(self, z):
        if self.activation_function == 'sigmoid':
            sig = self._activation(z)
            return sig * (1 - sig)
        elif self.activation_function == 'tanh':
            return 1 - np.power(np.tanh(z), 2)
        elif self.activation_function == 'relu':
            return np.where(z > 0, 1, 0)
        else:
            return np.ones_like(z)

    def forward_propagation(self, X):
        self.layer_outputs = [X]
        self.layer_inputs = []
        for i in range(len(self.weights)):
            z = np.dot(self.layer_outputs[-1], self.weights[i]) + self.biases[i]
            self.layer_inputs.append(z)
            a = self._activation(z) if i < len(self.weights) - 1 else z
            self.layer_outputs.append(a)
        return self.layer_outputs[-1]

    def backward_propagation(self, X, y):
        m = X.shape[0]
        weight_gradients = [np.zeros_like(w) for w in self.weights]
        bias_gradients = [np.zeros_like(b) for b in self.biases]

        delta = 2 * (self.layer_outputs[-1] - y) / m
        for i in reversed(range(len(self.weights))):
            weight_gradients[i] = np.dot(self.layer_outputs[i].T, delta)
            bias_gradients[i] = np.sum(delta, axis=0, keepdims=True)

            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self._activation_derivative(self.layer_inputs[i-1])

        return weight_gradients, bias_gradients

    def update_parameters(self, weight_gradients, bias_gradients):
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * weight_gradients[i]
            self.biases[i] -= self.learning_rate * bias_gradients[i]

    def fit(self, X, y):
        n_samples, input_size = X.shape
        output_size = 1
        y = np.array(y).reshape(-1, output_size)
        self._initialize_parameters(input_size, output_size)

        for epoch in range(self.epochs):
            indices = np.random.permutation(n_samples)
            if self.optimizer == 'sgd':
                for i in range(0, n_samples, self.batch_size):
                    batch_indices = indices[i:i+self.batch_size]
                    X_batch, y_batch = X[batch_indices], y[batch_indices]
                    self.forward_propagation(X_batch)
                    weight_gradients, bias_gradients = self.backward_propagation(X_batch, y_batch)
                    self.update_parameters(weight_gradients, bias_gradients)

            elif self.optimizer == 'minibatch_gd':
                for i in range(0, n_samples, self.batch_size):
                    batch_indices = indices[i:i+self.batch_size]
                    X_batch, y_batch = X[batch_indices], y[batch_indices]
                    self.forward_propagation(X_batch)
                    weight_gradients, bias_gradients = self.backward_propagation(X_batch, y_batch)
                    self.update_parameters(weight_gradients, bias_gradients)

            elif self.optimizer == 'fullbatch_gd':
                self.forward_propagation(X)
                weight_gradients, bias_gradients = self.backward_propagation(X, y)
                self.update_parameters(weight_gradients, bias_gradients)

            loss = self._loss(X, y)
            self.loss_history.append(loss)

            if loss < self.best_loss - self.tolerance:
                self.best_loss = loss
                self.early_stopping_epoch = epoch
            elif epoch - self.early_stopping_epoch > self.patience:
                print(f"Early stopping at epoch {epoch + 1} due to no improvement.")
                break

            if epoch % 100 == 0:
                print(f"Epoch {epoch + 1}/{self.epochs}, Loss: {loss:.4f}")

    def _loss(self, X, y):
        predictions = self.forward_propagation(X).reshape(-1)
        return np.mean((predictions - y.reshape(-1)) ** 2)

    def mean_absolute_error(self, y_true, y_pred):
        return np.mean(np.abs(y_true - y_pred))

    def rmse(self, y_true, y_pred):
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    def r_squared(self, y_true, y_pred):
        ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
        ss_residual = np.sum((y_true - y_pred) ** 2)
        return 1 - (ss_residual / ss_total)

    def evaluate(self, X, y):
        predictions = self.predict(X).reshape(-1)
        mse = self._loss(X, y)
        mae = self.mean_absolute_error(y.reshape(-1), predictions)
        rmse = self.rmse(y.reshape(-1), predictions)
        r2 = self.r_squared(y.reshape(-1), predictions)

        return {
            'MSE': mse,
            'MAE': mae,
            'RMSE': rmse,
            'R-squared': r2
        }

    def predict(self, X):
        return self.forward_propagation(X)

    def gradient_check(self, X, y, epsilon=1e-6, threshold=1e-6):
        output_size = 1
        y = np.array(y).reshape(-1, output_size)
        self.forward_propagation(X)
        weight_gradients_bp, bias_gradients_bp = self.backward_propagation(X, y)

        for l in range(len(self.weights)):
            weight_gradients_numerical = np.zeros_like(self.weights[l])
            it = np.nditer(self.weights[l], flags=['multi_index'], op_flags=['readwrite'])
            while not it.finished:
                idx = it.multi_index
                old_value = self.weights[l][idx]

                self.weights[l][idx] = old_value + epsilon
                loss_plus = self._loss(X, y)

                self.weights[l][idx] = old_value - epsilon
                loss_minus = self._loss(X, y)

                numerical_gradient = (loss_plus - loss_minus) / (2 * epsilon)
                weight_gradients_numerical[idx] = numerical_gradient

                self.weights[l][idx] = old_value
                it.iternext()

            difference = np.linalg.norm(weight_gradients_numerical - weight_gradients_bp[l]) / (np.linalg.norm(weight_gradients_numerical) + np.linalg.norm(weight_gradients_bp[l]))
            print(f"Gradient Check for weights at layer {l}:")
            if difference > threshold:
                print(f"  Gradient Check FAILED for weights at layer {l}")
            else:
                print(f"  Gradient Check PASSED for weights at layer {l}")

        for l in range(len(self.biases)):
            bias_gradients_numerical = np.zeros_like(self.biases[l])
            it = np.nditer(self.biases[l], flags=['multi_index'], op_flags=['readwrite'])
            while not it.finished:
                idx = it.multi_index
                old_value = self.biases[l][idx]

                self.biases[l][idx] = old_value + epsilon
                loss_plus = self._loss(X, y)

                self.biases[l][idx] = old_value - epsilon
                loss_minus = self._loss(X, y)

                numerical_gradient = (loss_plus - loss_minus) / (2 * epsilon)
                bias_gradients_numerical[idx] = numerical_gradient

                self.biases[l][idx] = old_value
                it.iternext()

            difference = np.linalg.norm(bias_gradients_numerical - bias_gradients_bp[l]) / (np.linalg.norm(bias_gradients_numerical) + np.linalg.norm(bias_gradients_bp[l]))
            print(f"Gradient Check for biases at layer {l}:")
            if difference > threshold:
                print(f"  Gradient Check FAILED for biases at layer {l}")
            else:
                print(f"  Gradient Check PASSED for biases at layer {l}")