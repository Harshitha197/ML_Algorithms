import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import multivariate_normal
from mpl_toolkits.mplot3d import Axes3D
import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from hmmlearn import hmm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.kde.kde import kde



# 2.2

import numpy as np
import matplotlib.pyplot as plt

def generate_synthetic_data():
    np.random.seed(42)  
    n_points_main = 3000
    radius_max = 2.0
    
    theta = 2 * np.pi * np.random.random(n_points_main)
    r = radius_max * np.sqrt(np.random.random(n_points_main))
    noise_scale = 0.3
    r = r + np.random.normal(0, noise_scale * r/radius_max, n_points_main)
    
    x1 = r * np.cos(theta)
    y1 = r * np.sin(theta)
    
    n_points_dense = 500
    dense_center = np.array([1.0, 1.0])
    std_dev = 0.15
    x2 = np.random.normal(dense_center[0], std_dev, n_points_dense)
    y2 = np.random.normal(dense_center[1], std_dev, n_points_dense)
    X = np.vstack([np.column_stack((x1, y1)), np.column_stack((x2, y2))])
    
    return X

def plot_synthetic_data(X):
    plt.figure(figsize=(8,8))
    plt.scatter(X[:3000, 0], X[:3000, 1], alpha=0.6, s=3.5, color='black')
    plt.scatter(X[3000:, 0], X[3000:, 1], alpha=0.6, s=3.5, color='black')
    plt.grid()
    plt.xlim(-4, 4)
    plt.ylim(-4, 4)
    plt.title('Synthetic Data Distribution')
    plt.show()

X = generate_synthetic_data()
plot_synthetic_data(X)
kde = KDE(bandwidth=0.25, kernel='gaussian')
kde.fit(X)
kde.visualize(X,plot_type ='2D')
kde.visualize(X,plot_type ='3D')


# 2.3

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


def plot_gmm(gmm, X, title="GMM Clustering"):

    plt.figure(figsize=(8, 8))
    log_resp = gmm.e_step(X)
    resp = np.exp(log_resp)
    cluster_labels = np.argmax(resp, axis=1)
    
    plt.scatter(X[:, 0], X[:, 1], c=cluster_labels, 
               cmap='tab10', alpha=0.6, s=5)
    
    plt.scatter(gmm.means[:, 0], gmm.means[:, 1], 
               c='red', marker='x', s=50, linewidth=3,
               label='Cluster Centers')
    
    plt.title(title)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


np.random.seed(42)
X = generate_synthetic_data()
for k in [2, 4, 8]:
    gmm = GMM(k=k)
    gmm.fit(X)
    plot_gmm(gmm, X, f'GMM Clustering (k={k})')




def compute_density(X_grid, means, covariances, weights):
    densities = []
    for i in range(len(means)):
        densities.append(weights[i] * multivariate_normal.pdf(
            X_grid,
            mean=means[i],
            cov=covariances[i]
        ))
    return np.sum(densities, axis=0)


def plot_gmm(gmm, X, title="GMM Clustering"):
    log_resp = gmm.e_step(X)
    resp = np.exp(log_resp)
    cluster_labels = np.argmax(resp, axis=1)
    
    fig = plt.figure(figsize=(12,6))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.scatter(X[:, 0], X[:, 1], c=cluster_labels, cmap='tab10', alpha=0.6, s=5)
    ax1.scatter(gmm.means[:, 0], gmm.means[:, 1], c='red', marker='x', s=50, linewidth=3, label='Cluster Centers')
    ax1.set_title(f'GMM Clustering (k={gmm.k})')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    
    gmm_density = compute_density(grid_points, gmm.means, gmm.covariances, gmm.weights).reshape(xx.shape)
    ax2.plot_surface(xx, yy, gmm_density, cmap='plasma')
    ax2.set_title(f'GMM Density (k={gmm.k})')
    
    plt.tight_layout()
    plt.show()

def compare_gmm(X):
    for k in [2, 4, 8]:
        gmm = GMM(k=k)
        gmm.fit(X)
        plot_gmm(gmm, X, f'GMM Clustering (k={k})')
X = generate_synthetic_data()
compare_gmm(X)


# 3-HMM

data_path = 'archive/recordings'
file_name = os.path.join(data_path, '0_george_0.wav')  # Adjust file name as needed

y, sr = librosa.load(file_name, sr=None)
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

plt.figure(figsize=(10, 6))
sns.heatmap(mfcc, cmap='viridis')
plt.title("MFCC Features for '0_george_0.wav'")
plt.xlabel("Time")
plt.ylabel("MFCC Coefficients")
plt.show()

plt.figure(figsize=(10, 6))
librosa.display.specshow(mfcc, x_axis='time', sr=sr, hop_length=512, cmap='viridis')
plt.colorbar(label='MFCC Coefficients')
plt.title("MFCC Spectrogram for '0_george_0.wav'")
plt.xlabel("Time")
plt.ylabel("MFCC Coefficients")
plt.show()


import os
import numpy as np
import librosa
from hmmlearn import hmm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data_path = 'archive/recordings'
n_mfcc = 13  
def load_data():
    data, labels = [], []
    for file_name in os.listdir(data_path):
        if file_name.endswith(".wav"):
            label = int(file_name.split('_')[0])
            file_path = os.path.join(data_path, file_name)
            y, sr = librosa.load(file_path)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
            data.append(mfcc.T)  # Transpose to (time, features)
            labels.append(label)
    return data, labels

data, labels = load_data()

train_data, test_data, train_labels, test_labels = train_test_split(
    data, labels, test_size=0.3, stratify=labels, random_state=42)

hmm_models = {}
for digit in range(10):
    digit_data = [mfcc for mfcc, label in zip(train_data, train_labels) if label == digit]
    lengths = [len(d) for d in digit_data]
    digit_data = np.concatenate(digit_data)
    
    model = hmm.GaussianHMM(n_components=5, covariance_type='diag', n_iter=100)
    model.fit(digit_data, lengths)
    hmm_models[digit] = model

def predict(model_dict, sample):
    scores = {digit: model.score(sample) for digit, model in model_dict.items()}
    return max(scores, key=scores.get)

predictions = [predict(hmm_models, mfcc) for mfcc in test_data]
accuracy = accuracy_score(test_labels, predictions)
print(f"Test Accuracy: {accuracy * 100:.2f}%")


import os
import numpy as np
import librosa
from hmmlearn import hmm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data_path = 'archive/recordings'
personal_recordings_path = 'archive/acquire_data/personal_rec'
n_mfcc = 13  # Number of MFCC coefficients

def load_data(path):
    data, labels = [], []
    for file_name in os.listdir(path):
        if file_name.endswith(".wav"):
            # Extract label from filename
            label = int(file_name.split('_')[0])
            file_path = os.path.join(path, file_name)
            y, sr = librosa.load(file_path)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
            data.append(mfcc.T)  # Transpose to (time, features)
            labels.append(label)
    return data, labels

fsdd_data, fsdd_labels = load_data(data_path)
train_data, test_data, train_labels, test_labels = train_test_split(
    fsdd_data, fsdd_labels, test_size=0.3, stratify=fsdd_labels, random_state=42)

hmm_models = {}
for digit in range(10):
    digit_data = [mfcc for mfcc, label in zip(train_data, train_labels) if label == digit]
    lengths = [len(d) for d in digit_data]
    digit_data = np.concatenate(digit_data)
    
    model = hmm.GaussianHMM(n_components=5, covariance_type='diag', n_iter=100)
    model.fit(digit_data, lengths)
    hmm_models[digit] = model

def predict(model_dict, sample):
    scores = {digit: model.score(sample) for digit, model in model_dict.items()}
    return max(scores, key=scores.get)

fsdd_predictions = [predict(hmm_models, mfcc) for mfcc in test_data]
fsdd_accuracy = accuracy_score(test_labels, fsdd_predictions)
print(f"FSDD Test Accuracy: {fsdd_accuracy * 100:.2f}%")

personal_data, personal_labels = load_data(personal_recordings_path)
personal_predictions = [predict(hmm_models, mfcc) for mfcc in personal_data]
personal_accuracy = accuracy_score(personal_labels, personal_predictions)
print(f"Personal Recordings Test Accuracy: {personal_accuracy * 100:.2f}%")

print("\n--- Comparison of Model Performance ---")
print(f"FSDD Test Accuracy: {fsdd_accuracy * 100:.2f}%")
print(f"Personal Recordings Test Accuracy: {personal_accuracy * 100:.2f}%")
