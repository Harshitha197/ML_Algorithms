import numpy as np

class MLPClassifier:
    def __init__(self, learning_rate, activation_function, optimizer, hidden_layers,neurons_per_layer, 
                 batch_size, epochs):
        
        self.learning_rate = learning_rate
        self.activation_function = activation_function
        self.optimizer = optimizer
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.batch_size = batch_size
        self.epochs = epochs
        self.weights = []
        self.biases = []

    def _initialize_parameters(self, input_size, output_size):
        layer_sizes = [input_size] + self.neurons_per_layer + [output_size]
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

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def activation_derivative(self, z):
        if self.activation_function == 'sigmoid':
            return z * (1 - z)
        elif self.activation_function == 'tanh':
            return 1 - np.power(z, 2)
        elif self.activation_function == 'relu':
            return np.where(z > 0, 1, 0)
        else:  
            return np.ones_like(z)

    def forward_propagation(self, X):
        self.layer_outputs = [X]  
        self.z_values = [] 
        
        for i in range(len(self.weights) - 1):
            z = np.dot(self.layer_outputs[-1], self.weights[i]) + self.biases[i]
            self.z_values.append(z)
            a = self.activation(z)
            self.layer_outputs.append(a)
        
        z_output = np.dot(self.layer_outputs[-1], self.weights[-1]) + self.biases[-1]
        self.z_values.append(z_output)
        output = self.softmax(z_output)
        self.layer_outputs.append(output)

        return output 

    def backward_propagation(self, X, y):
        m = X.shape[0]
        self.gradients = []
        
        output_error = self.layer_outputs[-1] - y 
        for i in reversed(range(len(self.weights))):
            if i == len(self.weights) - 1:
                layer_error = output_error
            else:
                layer_error = np.dot(layer_error, self.weights[i+1].T) * self.activation_derivative(self.layer_outputs[i+1])
            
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
            if self.optimizer == 'sgd': 
                for i in range(n_samples):
                    X_sample = X[i:i+1] 
                    y_sample = y[i:i+1]
                    self.forward_propagation(X_sample)
                    self.backward_propagation(X_sample, y_sample)
                    self.update_parameters()

            elif self.optimizer == 'minibatch_gd':  
                indices = np.random.permutation(n_samples)
                X_shuffled = X[indices]
                y_shuffled = y[indices]
                
                for i in range(0, n_samples, self.batch_size):
                    X_batch = X_shuffled[i:i + self.batch_size]
                    y_batch = y_shuffled[i:i + self.batch_size]
                    self.forward_propagation(X_batch)
                    self.backward_propagation(X_batch, y_batch)
                    self.update_parameters()

            elif self.optimizer == 'fullbatch_gd': 
                self.forward_propagation(X)
                self.backward_propagation(X, y)
                self.update_parameters()

            loss = self._loss(X, y)
            self.loss_history.append(loss)

            if loss < self.best_loss - self.tolerance:
                self.best_loss = loss
                self.best_weights = [w.copy() for w in self.weights]
                self.best_biases = [b.copy() for b in self.biases]
                self.early_stopping_epoch = epoch
                no_improvement_count = 0
            else:
                no_improvement_count += 1

            if no_improvement_count >= self.patience:
                print(f"Early stopping at epoch {epoch + 1} due to no improvement.")
                break

            if epoch % 100 == 0:
                print(f'Epoch {epoch + 1}/{self.epochs}, Loss: {loss:.4f}')

    def predict(self, X):
        probabilities = self.forward_propagation(X)
        return np.argmax(probabilities, axis=1)

    def accuracy(self, X, y):

        predictions = self.predict(X)
        if len(y.shape) > 1: 
            y = np.argmax(y, axis=1)
        accuracy = np.mean(predictions == y) 
        return accuracy

# used LLM for gradient check

    def gradient_check(self, X, y, epsilon=1e-7, threshold=1e-7):
        self.forward_propagation(X)
        self.backward_propagation(X, y)

        num_grads = []

        for i in range(len(self.weights)):
            num_grad_w = np.zeros_like(self.weights[i])
            for j in range(self.weights[i].shape[0]):
                for k in range(self.weights[i].shape[1]):
                    self.weights[i][j, k] += epsilon
                    loss_plus = self._loss(X, y)

                    self.weights[i][j, k] -= 2 * epsilon
                    loss_minus = self._loss(X, y)

                    num_grad_w[j, k] = (loss_plus - loss_minus) / (2 * epsilon)
                    self.weights[i][j, k] += epsilon

            num_grads.append(num_grad_w)
        passed = True

        for i in range(len(self.gradients)):
            weight_grad, bias_grad = self.gradients[i]
            num_grad = num_grads[i]
            diff = np.linalg.norm(weight_grad - num_grad) / (np.linalg.norm(weight_grad) + np.linalg.norm(num_grad))

            if diff >= threshold:
                passed = False

            print(f'Gradient check for layer {i + 1}: Difference = {diff}')

        if passed:
            print("Gradient checking passed")
        else:
            print("Gradient checking failed")

    def _loss(self, X, y):
        y_pred = self.forward_propagation(X)
        loss = -np.sum(y * np.log(y_pred + 1e-9)) / y.shape[0]  # Add epsilon to avoid log(0)
        return loss