import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

class LinearRegression:
    def __init__(self, degree=1, learning_rate=0.01, iterations=1000, lambda_param=0, reg_type=None):
        self.degree = degree
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.lambda_param = lambda_param
        self.reg_type = reg_type
        self.coefficients = None

    def _polynomial_features(self, A):
        return np.column_stack([A**i for i in range(self.degree + 1)])

    def fit(self, A, b):
        A_poly = self._polynomial_features(A)
        self.coefficients = np.zeros(A_poly.shape[1])

        for _ in range(self.iterations):
            b_pred = A_poly.dot(self.coefficients)
            error = b_pred - b

            gradient = A_poly.T.dot(error) / len(b)
            
            if self.reg_type == 'L1':
                gradient += self.lambda_param * np.sign(self.coefficients)
            elif self.reg_type == 'L2':
                gradient += self.lambda_param * self.coefficients
            
            self.coefficients -= self.learning_rate * gradient
            # Trains the model using gradient descent to optimize the coefficients

    def predict(self, A):
        A_poly = self._polynomial_features(A)
        return A_poly.dot(self.coefficients)

    def mse(self, A, b):
        b_pred = self.predict(A)
        return np.mean((b - b_pred)**2)

    def variance(self, A, b):
        b_pred = self.predict(A)
        return np.var(b - b_pred)

    def std(self, A, b):
        return np.sqrt(self.variance(A, b))