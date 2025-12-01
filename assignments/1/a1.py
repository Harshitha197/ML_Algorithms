import os
import sys
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter

sys.path.insert(0,os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


from models.knn.knn import KNN
from performance_measures.knn.metrics import Metrics
from models.linear_regression.linear_regression import LinearRegression


# Loading the data
current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, '..', '..', 'data', 'external', 'spotify.csv')
data = pd.read_csv(csv_path, low_memory=False)
print(data.head())


# Cleaning and Preprocessing the data

unique_data = data.drop_duplicates(subset=['track_id'])
unique_data = unique_data.drop_duplicates(subset=['track_name','artists'])
unique_data = unique_data.dropna(subset=['artists'])
unique_data['explicit']= unique_data['explicit'].astype(int)
print(unique_data.describe().transpose())

unique_data.shape
# unique_data.to_csv('new_dataset.csv', index=False)

N_features = ['popularity', 'duration_ms','danceability','energy','loudness',
              'speechiness','acousticness','instrumentalness','liveness',
              'valence', 'tempo','time_signature']

# Taking only numeric features from the new data set after removing duplicates.
numeric_data = unique_data[N_features]
genre_counts = unique_data['track_genre'].value_counts()

# Create a bar plot
plt.figure(figsize=(18,6))
sns.barplot(x=genre_counts.index, y=genre_counts.values)
plt.title('Number of Songs per Genre', fontsize=16)
plt.xlabel('Genre', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=90, ha='right')
plt.tight_layout()
plt.show()

# histogram of frequencies 
# unique_data.drop(unique_data.columns[0], axis=1)


unique_data.hist(figsize=(15,10), bins=30, color='lightgreen', edgecolor='black')
plt.suptitle('Distribution of Numerical Features: Histogram', fontsize=18)
plt.xlabel('Feature Value', fontsize=14)
plt.ylabel('Frequency', fontsize=14)
plt.tight_layout(rect=[0, 0, 0.9, 0.9]) 
plt.show()

# Plotting the correlation for the numerical features
correlation_matrix = numeric_data.corr()
plt.figure(figsize=(18,6))
sns.heatmap(correlation_matrix, annot=True, cmap='viridis')
plt.title('Correlation Matrix of Numerical Features')
plt.show()


# .....................
# Function to calculate correlation of features with the target variable (track_genre)
# Took Help From LLM 
def calculate_feature_importance(df, track_genre, N_features):

    df_encoded = df.copy()
    df_encoded[track_genre] = df_encoded[track_genre].astype('category').cat.codes
    numerical_df_encoded = df_encoded[N_features]
    feature_importance = numerical_df_encoded.corrwith(df_encoded[track_genre])
    feature_importance = feature_importance.abs().sort_values(ascending=False)
    return feature_importance
feature_importance = calculate_feature_importance(unique_data, 'track_genre', N_features)
print("Feature importance based on correlation with track_genre:")
print(feature_importance)
plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importance.values, y=feature_importance.index)
plt.title('Feature Importance Based on Correlation with track_genre')
plt.xlabel('Correlation with track_genre')
plt.ylabel('Feature')
plt.show()

fig, axes = plt.subplots(len(N_features), 2, figsize=(20, 5*len(N_features)))
fig.suptitle('Distribution of Numerical Features: Box Plots and Histograms', fontsize=24)

for i, feature in enumerate(N_features):
    sns.boxplot(x=unique_data[feature], ax=axes[i, 0], color='violet')
    axes[i, 0].set_title(f'Box Plot of {feature}')
    axes[i, 0].set_xlabel('')

    sns.histplot(unique_data[feature], bins=50, kde=True, ax=axes[i, 1], color='lightgreen', edgecolor='black')
    axes[i, 1].set_title(f'Histogram of {feature}')
    axes[i, 1].set_xlabel('')

plt.tight_layout()
plt.subplots_adjust(top=0.95)
plt.show()

print('\n')

# Normalisation for some numerical attributes
def numerical_normalize(X):
    X_min = X.min()
    X_max = X.max()
    return (X - X_min)/(X_max - X_min)

N_features = ['popularity','duration_ms','loudness','tempo','time_signature']
for feature in N_features:
    unique_data[feature] = numerical_normalize(unique_data[feature])

print(unique_data[N_features].describe().transpose())


print('\n')
#  Arists Frequency Vs Track_Genre
# Used LLM here..........
artist_freq = unique_data['artists'].value_counts(normalize=True)
unique_data['artist_freq'] = unique_data['artists'].map(artist_freq)
if unique_data['artist_freq'].isna().any() or unique_data['track_genre'].isna().any():
    print("Warning: NaN values found. Removing them for visualization.")
    valid_data = unique_data.dropna(subset=['artist_freq', 'track_genre'])
else:
    valid_data = unique_data

fig, ax = plt.subplots(figsize=(18, 8))  

# Visualize the distribution of artist frequency across different track genres
valid_data.boxplot(column='artist_freq', by='track_genre', grid=False, ax=ax)
ax.set_title('Artist Frequency by Track Genre')
ax.set_xlabel('Track Genre')
ax.set_ylabel('Artist Frequency')
plt.suptitle('')
plt.xticks(rotation=90)
plt.show()
unique_data.describe()

print('\n')


# Randomly Shuffling and Splitting the Dataset.

def imp_features(data):
    X = data[['popularity', 'danceability', 'energy', 'loudness','duration_ms',
              'speechiness', 'acousticness', 'instrumentalness', 
              'liveness', 'valence', 'tempo', 'time_signature']].values
    Y = data['track_genre'].values
    return X, Y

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
   
X, Y = imp_features(unique_data)
X_train, X_test, X_val, y_train, y_test, y_val = shuffle_split(X, Y)
knn = KNN(k=3, distance_metric='euclidean')
knn.fit(X_train, y_train)

# Predict on the validation set
y_pred = knn.predict(X_val)

# Initialize Metrics class with true and predicted labels
metrics = Metrics(y_val, y_pred)

print("Accuracy:", metrics.accuracy())
print("Precision:", metrics.precision())
print("Recall:", metrics.recall())
print("F1 Score (Macro):", metrics.f1_score(average='macro'))
print("F1 Score (Micro):", metrics.f1_score(average='micro'))


# Used Chatgpt to plot this..................................................................................................................

# Define the range of k values
# k_values = [1]
# results = {
#     "k": [],
#     "distance_metric": [],
#     "accuracy": [],
#     "precision": [],
#     "recall": [],
#     "f1_score_macro": [],
#     "f1_score_micro": []
# }

# # Loop over each distance metric and each k value
# for distance_metric in ['euclidean', 'manhattan']:
#     for k in k_values:
#         # Initialize and train the KNN model
#         knn = KNN(k=k, distance_metric=distance_metric)
#         knn.fit(X_train, y_train)

#         # Predict on the validation set
#         y_pred = knn.predict(X_val)

#         # Initialize the Metrics class
#         metrics = Metrics(y_val, y_pred)

#         # Store the results
#         results['k'].append(k)
#         results['distance_metric'].append(distance_metric)
#         results['accuracy'].append(metrics.accuracy())
#         results['precision'].append(metrics.precision())
#         results['recall'].append(metrics.recall())
#         results['f1_score_macro'].append(metrics.f1_score(average='macro'))
#         results['f1_score_micro'].append(metrics.f1_score(average='micro'))

# # Convert the results dictionary to a DataFrame for easier plotting
# # import pandas as pd
# results_df = pd.DataFrame(results)

# # Plotting the results
# plt.figure(figsize=(14, 10))

# # Accuracy plot
# plt.subplot(2, 2, 1)
# for metric in ['euclidean', 'manhattan']:
#     subset = results_df[results_df['distance_metric'] == metric]
#     plt.plot(subset['k'], subset['accuracy'], label=f'Accuracy - {metric}')
# plt.title('Accuracy vs k')
# plt.xlabel('k')
# plt.ylabel('Accuracy')
# plt.legend()

# # Precision plot
# plt.subplot(2, 2, 2)
# for metric in ['euclidean', 'manhattan']:
#     subset = results_df[results_df['distance_metric'] == metric]
#     plt.plot(subset['k'], subset['precision'], label=f'Precision - {metric}')
# plt.title('Precision vs k')
# plt.xlabel('k')
# plt.ylabel('Precision')
# plt.legend()

# # Recall plot
# plt.subplot(2, 2, 3)
# for metric in ['euclidean', 'manhattan']:
#     subset = results_df[results_df['distance_metric'] == metric]
#     plt.plot(subset['k'], subset['recall'], label=f'Recall - {metric}')
# plt.title('Recall vs k')
# plt.xlabel('k')
# plt.ylabel('Recall')
# plt.legend()

# # F1 Score (Macro) plot
# plt.subplot(2, 2, 4)
# for metric in ['euclidean', 'manhattan']:
#     subset = results_df[results_df['distance_metric'] == metric]
#     plt.plot(subset['k'], subset['f1_score_macro'], label=f'F1 Score (Macro) - {metric}')
# plt.title('F1 Score (Macro) vs k')
# plt.xlabel('k')
# plt.ylabel('F1 Score (Macro)')
# plt.legend()

# plt.tight_layout()





# plt.show()

# knn.fit(X_train, y_train)

# Predict on the validation set
# y_pred = knn.predict(X_val)

# Initialize Metrics class with true and predicted labels
# metrics = Metrics(y_val, y_pred)


# Linear Regression...............................................................................................................
# import numpy as np
# import matplotlib.pyplot as plt
# import pandas as pd


# current_dir1 = os.path.dirname(os.path.abspath(__file__))
csv_path1 = os.path.join(current_dir, '..', '..', 'data', 'external', 'linreg.csv')
data1 = pd.read_csv(csv_path1)
A = data1.iloc[:, 0].values
b = data1.iloc[:, 1].values

indices = np.arange(A.shape[0])
np.random.seed(42)
np.random.shuffle(indices)
A = A[indices]
b = b[indices]

train_size = int(0.8 * len(A))
val_size = int(0.1 * len(A))

A_train = A[:train_size]
b_train = b[:train_size]

A_val = A[train_size:train_size + val_size]
b_val = b[train_size:train_size + val_size]

A_test = A[train_size + val_size:]
b_test = b[train_size + val_size:]

def polynomial_features(A, degree):
    A_poly = np.ones((A.shape[0], degree + 1))
    for i in range(1, degree + 1):
        A_poly[:, i] = A ** i
    return A_poly

def fit_polynomial(A, b, degree):
    A_poly = polynomial_features(A, degree)
    theta = np.linalg.inv(A_poly.T @ A_poly) @ A_poly.T @ b
    return theta

def predict_polynomial(A, theta):
    A_poly = polynomial_features(A, len(theta) - 1)
    return A_poly @ theta

degree = 1
theta_poly = fit_polynomial(A_train, b_train, degree)

A_range = np.linspace(A.min(), A.max(), 100)
b_poly_pred = predict_polynomial(A_range, theta_poly)

theta_linear = fit_polynomial(A_train, b_train, degree=1)
b_linear_pred = predict_polynomial(A_range, theta_linear)

plt.figure(figsize=(10, 6))
plt.scatter(A_train, b_train, label='Train', alpha=0.7)
plt.scatter(A_val, b_val, label='Validation', alpha=0.7)
plt.scatter(A_test, b_test, label='Test', alpha=0.7)
plt.plot(A_range, b_poly_pred, color='black', label=f'Polynomial Fit (Degree {degree})')
plt.legend()
plt.title('Data Splits Visualization with Polynomial and Linear Regression')
plt.xlabel('A')
plt.ylabel('Y')
# plt.savefig('assignments/1/figures/data_splits_with_poly_and_linear_fit.png')
plt.show()
plt.close()

# degree ==1
model_deg1 = LinearRegression(degree=1, learning_rate=0.01, iterations=1000)
model_deg1.fit(A_train, b_train)

train_mse = model_deg1.mse(A_train, b_train)
train_std = model_deg1.std(A_train, b_train)
train_var = model_deg1.variance(A_train, b_train)

val_mse = model_deg1.mse(A_val, b_val)
val_std = model_deg1.std(A_val, b_val)
val_var = model_deg1.variance(A_val, b_val)

test_mse = model_deg1.mse(A_test, b_test)
test_std = model_deg1.std(A_test, b_test)
test_var = model_deg1.variance(A_test, b_test)

print(f"Degree 1 - Train MSE: {train_mse:.2f}, STD: {train_std:.2f}, Variance: {train_var:.2f}")
# print(f"Degree 1 - Test MSE: {test_mse:.2f}, STD: {test_std:.2f}, Variance: {test_var:.2f}")
print(f"Degree 1 - val MSE: {val_mse:.2f}, STD: {val_std:.2f}, Variance: {val_var:.2f}")
print(f"Degree 1 - Test MSE: {test_mse:.2f}, STD: {test_std:.2f}, Variance: {test_var:.2f}")

plt.figure(figsize=(10, 6))
plt.scatter(A_train, b_train, label='Training Data')
X_plot = np.linspace(A_train.min(), A_train.max(), 100)
y_plot = model_deg1.predict(X_plot)
plt.plot(X_plot, y_plot, color='red', label='Fitted Line')
plt.legend()
plt.title('Degree 1 Fit')
plt.xlabel('X')
plt.ylabel('Y')
# plt.savefig('assignments/1/figures/degree1_fit.png')
plt.show()
plt.close()


# degree >1


def find_best_model(A_train, b_train, A_val, b_val, degrees, learning_rates, max_iterations=1000):
    best_mse = float('inf')
    best_degree = None
    best_learning_rate = None
    
    for degree in degrees:
        for learning_rate in learning_rates:
            model = LinearRegression(degree=degree, learning_rate=learning_rate, iterations=max_iterations)
            model.fit(A_train, b_train)
            val_mse = model.mse(A_val, b_val)
            
            if val_mse < best_mse:
                best_mse = val_mse
                best_degree = degree
                best_learning_rate = learning_rate
    
    return best_degree, best_learning_rate

# Define the degrees and learning rates to test
degrees = [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21]
learning_rates = [0.001, 0.01, 0.1]

best_degree, best_learning_rate = find_best_model(A_train, b_train, A_val, b_val, degrees, learning_rates)

print(f"Best Degree: {best_degree}")
print(f"Best Learning Rate: {best_learning_rate}")

# Train the best model
best_model = LinearRegression(degree=best_degree, learning_rate=best_learning_rate, iterations=1000)
model_deg1.fit(A_train, b_train)

train_mse = model_deg1.mse(A_train, b_train)
train_std = model_deg1.std(A_train, b_train)
train_var = model_deg1.variance(A_train, b_train)

val_mse = model_deg1.mse(A_val, b_val)
val_std = model_deg1.std(A_val, b_val)
val_var = model_deg1.variance(A_val, b_val)

test_mse = model_deg1.mse(A_test, b_test)
test_std = model_deg1.std(A_test, b_test)
test_var = model_deg1.variance(A_test, b_test)

print(f"Best Degree - Train MSE: {train_mse:.3f}, STD: {train_std:.3f}, Variance: {train_var:.3f}")
print(f"Best Degree - Test MSE: {test_mse:.3f}, STD: {test_std:.3f}, Variance: {test_var:.3f}")
print(f"Best Degree - Val MSE: {val_mse:.3f}, STD: {val_std:.3f}, Variance: {val_var:.3f}")

# Optionally save the coefficients
# best_model.save_coefficients('best_model_coefficients.npy')


# regularization
csv_path2 = os.path.join(current_dir, '..', '..', 'data', 'external', 'regularisation.csv')
data2 = pd.read_csv(csv_path2)
A = data2.iloc[:, 0].values
b = data2.iloc[:, 1].values

indices = np.arange(A.shape[0])
np.random.seed(42)
np.random.shuffle(indices)
A = A[indices]
b = b[indices]

train_size = int(0.8 * len(A))
val_size = int(0.1 * len(A))

A_train = A[:train_size]
b_train = b[:train_size]

A_val = A[train_size:train_size + val_size]
b_val = b[train_size:train_size + val_size]

A_test = A[train_size + val_size:]
b_test = b[train_size + val_size:]

plt.scatter(A_train, b_train, color='blue', label='Training Data')
plt.xlabel('Independent Variable')
plt.ylabel('Dependent Variable')
plt.title('Training Dataset')
plt.legend()
plt.show()

# L1 and L2 comparision
# generated by LLM

def plot_regularization_results(A_train, b_train, A_val, b_val, regularization_types, alpha):
    fig, axs = plt.subplots(3, 7, figsize=(28, 12), sharex=True, sharey=True)
    fig.suptitle(f'Polynomial Fits with {regularization_types[0]} and {regularization_types[1]} Regularization (α={alpha})', fontsize=16)

    for reg_type in regularization_types:
        for degree in range(1, 22):
            row = (degree - 1) // 7
            col = (degree - 1) % 7
            ax = axs[row, col]

            model = LinearRegression(degree=degree, learning_rate=0.01, iterations=1000, lambda_param=alpha, reg_type=reg_type)
            model.fit(A_train, b_train)

            x_curve = np.linspace(A_train.min(), A_train.max(), 100).reshape(-1, 1)
            y_curve = model.predict(x_curve)

            ax.scatter(A_train, b_train, color='blue', alpha=0.5, s=10, label='Train')
            
            ax.scatter(A_val, b_val, color='green', alpha=0.5, s=10, label='Validation')
            
            ax.plot(x_curve, y_curve, color='red' if reg_type == 'L1' else 'black', label=reg_type)

            ax.set_title(f'Degree {degree}')
            
            if degree == 1:
                ax.legend(loc='upper left', fontsize='x-small')

            ax.set_xticks([])
            ax.set_yticks([])

    for i in range(21, 21):
        fig.delaxes(axs.flatten()[i])

    plt.tight_layout()
    plt.show()

plot_regularization_results(A_train, b_train, A_val, b_val, ['L1', 'L2'], alpha=0.1)
