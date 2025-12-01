class MLPClassifier_MultiLabel:
    def __init__(self, learning_rate, activation_function, optimizer, hidden_layers, neurons_per_layer, batch_size, epochs,threshold):
        self.learning_rate = learning_rate
        self.activation_function = activation_function
        self.optimizer = optimizer
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.batch_size = batch_size
        self.epochs = epochs
        self.threshold = threshold
        self.weights = []
        self.biases = []
        self.loss_history = []

    def _initialize_parameters(self, input_size, output_size):
        layer_sizes = [input_size] + self.hidden_layers + [output_size]
        self.weights = []
        self.biases = []
        for i in range(1, len(layer_sizes)):
            self.weights.append(np.random.randn(layer_sizes[i-1], layer_sizes[i]) * 0.1)
            self.biases.append(np.zeros((1, layer_sizes[i])))

    def activation(self, z):
        if self.activation_function == 'sigmoid':
            return 1 / (1 + np.exp(-z))
        elif self.activation_function == 'tanh':
            return np.tanh(z)
        elif self.activation_function == 'relu':
            return np.maximum(0, z)
        else:  
            return z

    def activation_derivative(self, z):
        if self.activation_function == 'sigmoid':
            sig = self.sigmoid(z)
            return sig * (1 - sig)
        elif self.activation_function == 'tanh':
            return 1 - np.power(z, 2)
        elif self.activation_function == 'relu':
            return np.where(z > 0, 1, 0)
        else:  
            return np.ones_like(z)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def forward_propagation(self, X):
        self.layer_outputs = [X]
        for i in range(len(self.weights) - 1):
            z = np.dot(self.layer_outputs[-1], self.weights[i]) + self.biases[i]
            a = self.activation(z)
            self.layer_outputs.append(a)

        z_output = np.dot(self.layer_outputs[-1], self.weights[-1]) + self.biases[-1]
        output = self.sigmoid(z_output)  # Sigmoid for multi-label output
        self.layer_outputs.append(output)
        return output

    def backward_propagation(self, X, y):
        m = X.shape[0]
        output_error = self.layer_outputs[-1] - y
        self.gradients = []
        for i in reversed(range(len(self.weights))):
            layer_error = output_error if i == len(self.weights) - 1 else np.dot(layer_error, self.weights[i+1].T) * self.activation_derivative(self.layer_outputs[i+1])
            weight_grad = np.dot(self.layer_outputs[i].T, layer_error) / m
            bias_grad = np.sum(layer_error, axis=0, keepdims=True) / m
            self.gradients.insert(0, (weight_grad, bias_grad))

    def update_parameters(self):
        if self.optimizer == 'sgd':
            for i in range(len(self.weights)):
                self.weights[i] -= self.learning_rate * self.gradients[i][0]
                self.biases[i] -= self.learning_rate * self.gradients[i][1]

    def fit(self, X, y):
        n_samples, input_size = X.shape
        output_size = y.shape[1]
        self._initialize_parameters(input_size, output_size)
        
        for epoch in range(self.epochs):
            self.forward_propagation(X)
            self.backward_propagation(X, y)
            self.update_parameters()
            loss = self._loss(X, y)
            self.loss_history.append(loss)
            if (epoch + 1) % 100 == 0:
                print(f'Epoch {epoch + 1}/{self.epochs}, Loss: {loss:.4f}')

    def _loss(self, X, y):
        y_pred = self.forward_propagation(X)
        loss = -np.mean(y * np.log(y_pred + 1e-9) + (1 - y) * np.log(1 - y_pred + 1e-9))  # Binary cross-entropy
        return loss

    def predict(self, X):
        probabilities = self.forward_propagation(X)
        return (probabilities >= self.threshold).astype(int)



    def evaluate(self, X, y_true):
        y_pred = self.predict(X)
        correct_predictions = np.sum(y_pred == y_true) / len(y_pred) * len(y_pred[0])
        hamming = hamming_loss(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='macro',zero_division =1)
        recall = recall_score(y_true, y_pred, average='macro',zero_division =1)
        f1 = f1_score(y_true, y_pred, average='macro',zero_division = 1)
        
        return correct_predictions, hamming, precision, recall, f1

