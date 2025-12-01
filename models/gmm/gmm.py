import numpy as np
from scipy.stats import multivariate_normal
import matplotlib.pyplot as plt

class GMM:
    def __init__(self, k, max_iter=100, tol=1e-6, reg_covar=1e-6):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
    
    def fit(self, X):
        n_samples, n_features = X.shape
        self.weights = np.ones(self.k) / self.k
        self.means = X[np.random.choice(n_samples, self.k, replace=False)]
        self.covariances = [np.eye(n_features) for _ in range(self.k)]  # Initialize with identity matrices
        
        log_likelihood = -np.inf
        self.log_likelihoods = []
        
        for i in range(self.max_iter):
            log_responsibilities = self.e_step(X)
            self.m_step(X, log_responsibilities)
            
            new_log_likelihood = self.getLikelihood(X)
            self.log_likelihoods.append(new_log_likelihood)
            
            if np.abs(new_log_likelihood - log_likelihood) < self.tol:
                break
            log_likelihood = new_log_likelihood
        
        return self
    
    def e_step(self, X):
        n_samples = X.shape[0]
        log_likelihoods = np.zeros((n_samples, self.k))

        for c in range(self.k):
            if np.linalg.cond(self.covariances[c]) > 1e12:
                print(f"Covariance matrix for cluster {c} is near-singular. Reinitializing covariance...")
                self.covariances[c] = np.eye(X.shape[1])
            log_likelihoods[:, c] = np.log(self.weights[c]) + multivariate_normal.logpdf(
                X, mean=self.means[c], cov=self.covariances[c], allow_singular=True
            )

        max_log_likelihoods = np.max(log_likelihoods, axis=1, keepdims=True)
        log_total_likelihood = np.log(np.sum(np.exp(log_likelihoods - max_log_likelihoods), axis=1, keepdims=True)) + max_log_likelihoods
        log_responsibilities = log_likelihoods - log_total_likelihood

        return log_responsibilities
    
    def m_step(self, X, log_responsibilities):
        n_samples = X.shape[0]
        responsibilities = np.exp(log_responsibilities)
        
        for c in range(self.k):
            resp_c = responsibilities[:, c]
            total_resp_c = np.sum(resp_c)
            self.weights[c] = total_resp_c / n_samples
            self.means[c] = np.sum(resp_c[:, np.newaxis] * X, axis=0) / total_resp_c
            
            diff = X - self.means[c]
            self.covariances[c] = np.dot(resp_c * diff.T, diff) / total_resp_c
            
            self.covariances[c] += self.reg_covar * np.eye(X.shape[1])
    
    def getLikelihood(self, X):
        num_samples = X.shape[0]
        log_likelihood = 0.0

        log_weighted_sum = np.zeros(num_samples)  

        for w, m, c in zip(self.weights, self.means, self.covariances):
            log_density = multivariate_normal.logpdf(
                X, mean=m, cov=c, allow_singular=True)
            log_weighted_sum = np.logaddexp(
                log_weighted_sum, np.log(w + 1e-10) + log_density)

        log_likelihood = log_weighted_sum.sum() 
        return log_likelihood


