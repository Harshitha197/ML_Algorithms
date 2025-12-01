import os
import sys
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, hamming_loss

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.mlp_c.mlp_c import MLPClassifier
from models.mlp_ml.mlp_ml import MLPClassifier_MultiLabel
from models.mlp_r.mlp_r import MLPRegressor
from models.autoencoders.autoencoders import AutoEncoder
from models.knn_new.knn_new import KNN
from performance_measures.knn.metrics import Metrics

#  2 - MLP Classification ==========================

# 2.1 data analysis ----------------------

current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, '..', '..', 'data', 'interim', 'WineQT.csv')
data = pd.read_csv(csv_path, low_memory=False)
# data.head()
print(data.describe())

plt.figure(figsize=(10, 6))
sns.set(style="whitegrid")
colors = sns.color_palette("magma", len(data['quality'].unique()))

ax = data['quality'].value_counts().sort_index().plot(
    kind='bar',
    color=colors,
    width=0.7,
    edgecolor='black'
)
num_cols = data.columns.tolist()

plt.figure(figsize=(16, 12))
for i, column in enumerate(num_cols):
    plt.subplot(4, 4, i + 1)
    plt.hist(data3[column], bins=30, color='c', edgecolor='black')
    plt.title(f'Distribution of {column}')
    plt.xlabel(column)
    plt.ylabel('Frequency')
    plt.grid(True)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
sns.set(style="whitegrid")
colors = sns.color_palette("magma", len(data['quality'].unique()))

ax = data['quality'].value_counts().sort_index().plot(
    kind='bar',
    color=colors,
    width=0.7,
    edgecolor='black'
)

plt.xlabel('Wine Quality', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.title('Distribution of Wine Quality', fontsize=14, weight='bold')
plt.xticks(rotation=0, fontsize=10)
plt.yticks(fontsize=10)
plt.grid(axis='y', linestyle='--', alpha=0.7)

for p in ax.patches:
    ax.annotate(
        f'{int(p.get_height())}', 
        (p.get_x() + p.get_width() / 2, p.get_height()), 
        ha='center',
        va='bottom',
        fontsize=10, 
        color='black'  
    )
    
plt.tight_layout()
plt.show()


X = data.drop(columns=['quality','Id']) 
y = data['quality'] 
y_onehot = pd.get_dummies(y).values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train_val, X_test, y_train_val, y_test = train_test_split(X_scaled, y_onehot, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)

print(f"Training set size: {X_train.shape}, {y_train.shape}")
print(f"Validation set size: {X_val.shape}, {y_val.shape}")
print(f"Test set size: {X_test.shape}, {y_test.shape}")

# X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
# y_train = y_train.to_numpy()


# 2.2 model MLP classifier -------------------------

model = MLPClassifier(
    learning_rate=0.01, 
    activation_function='relu', 
    optimizer='sgd', 
    hidden_layers=2, 
    neurons_per_layer=[64, 32],
    batch_size=32, 
    epochs=500
)

model.fit(X_train, y_train)
subset_X = X_train[:30]
subset_y = y_train[:30]

print("Performing Gradient Check:")
model.gradient_check(subset_X, subset_y)
test_accuracy = model.accuracy(X_test, y_test)
print(f'Test Accuracy: {test_accuracy * 100:.2f}%')

# 2.3 W and B------------------------------------
# code commented at last and results at W & B and README


# 2.4 best model and evaluating on metrics------------------

best_model_params = {
    'learning_rate': 0.01,
    'epochs': 10,
    'batch_size': 64,
    'activation_function': 'sigmoid',
    'hidden_layers': [128, 64, 32],
    'neurons_per_layer': 64,
    'optimizer': 'sgd'
}

model = MLPClassifier(
    learning_rate=best_model_params['learning_rate'],
    activation_function=best_model_params['activation_function'],
    optimizer=best_model_params['optimizer'],
    hidden_layers=best_model_params['hidden_layers'],
    neurons_per_layer=[best_model_params['neurons_per_layer']] * len(best_model_params['hidden_layers']),
    batch_size=best_model_params['batch_size'],
    epochs=best_model_params['epochs']
)

model.fit(X_train, y_train)

y_test_pred = model.predict(X_test)
y_test_true = np.argmax(y_test, axis=1)

test_accuracy = accuracy_score(y_test_true, y_test_pred)
test_precision = precision_score(y_test_true, y_test_pred, num_classes=y_test.shape[1])
test_recall = recall_score(y_test_true, y_test_pred, num_classes=y_test.shape[1])
test_f1 = f1_score(test_precision, test_recall)

print("Test Metrics:")
print(f"Accuracy: {test_accuracy:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall: {test_recall:.4f}")
print(f"F1 Score: {test_f1:.4f}")

# 2.5 analyzing hyperparameter effects------------------------


def plot_loss(losses, labels, title):
    plt.figure(figsize=(10, 6))
    for loss, label in zip(losses, labels):
        plt.plot(loss, label=label)
    plt.title(title)
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid()
    plt.show()

n_epochs = 500

activation_functions = ['sigmoid', 'tanh', 'relu', 'linear']
losses_activation = []

for activation in activation_functions:
    print(f"Training with activation function: {activation}")
    
    model = MLPClassifier(
        learning_rate=0.01,
        activation_function=activation,
        optimizer='sgd',
        hidden_layers=[64, 32],
        neurons_per_layer=[64, 32],
        batch_size=32,
        tolerance=1e-5,  
        epochs=n_epochs 
    )
    
    model.fit(X_train, y_train)
    losses_activation.append(model.loss_history)
plot_loss(losses_activation, activation_functions, "Effect of Non-linearity on Loss")

learning_rates = [0.001, 0.005, 0.01]
losses_lr = []

for lr in learning_rates:
    print(f"Training with learning rate: {lr}")
    
    model = MLPClassifier(
        learning_rate=lr,
        activation_function='relu',
        optimizer='sgd',
        hidden_layers=[64, 32],
        neurons_per_layer=[64, 32],
        batch_size=32,
        epochs=n_epochs  
    )
    model.fit(X_train, y_train)
    losses_lr.append(model.loss_history)
plot_loss(losses_lr, learning_rates, "Effect of Learning Rate on Loss")

batch_sizes = [32, 64, 128]
losses_batch = []

for batch_size in batch_sizes:
    print(f"Training with batch size: {batch_size}")
    
    model = MLPClassifier(
        learning_rate=0.01,
        activation_function='relu',
        optimizer='minibatch_gd',
        hidden_layers=[64, 32],
        neurons_per_layer=[64, 32],
        batch_size=batch_size,
        epochs=n_epochs  
    )
    
    model.fit(X_train, y_train)
    losses_batch.append(model.loss_history)

plot_loss(losses_batch, batch_sizes, "Effect of Batch Size on Loss")

# 2.6 Multi Label Classification -----------------------------

csv_path = os.path.join(current_dir, '..', '..', 'data', 'interim', 'advertisement.csv')
data2 = pd.read_csv(csv_path, low_memory=False).drop(columns=['city'])

# data2.head()

data2['married'] = data2['married'].astype(int)
cat_columns = ['gender', 'education', 'occupation', 'most bought item']
data_encoded = pd.get_dummies(data2[cat_columns], prefix=cat_columns).astype(int)

data2['labels_split'] = data2['labels'].apply(lambda x: x.split())

unique_labels = set(label for labels in data2['labels_split'] for label in labels)

for label in unique_labels:
    data2[label] = data2['labels_split'].apply(lambda x: 1 if label in x else 0)

data2 = data2.drop(['labels', 'labels_split'], axis=1)
data_encoded=pd.concat([data2.drop(columns=['gender', 'education', 'occupation', 'most bought item']),data_encoded],axis=1)
print(data_encoded.head())


scaler_minmax = MinMaxScaler()
data_encoded[['age', 'income', 'children', 'purchase_amount']] = scaler_minmax.fit_transform(data_encoded[['age', 'income', 'children', 'purchase_amount']])

X = data_encoded.drop(columns=unique_labels).values
y = data_encoded[list(unique_labels)].values

X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)

print(f"Training set size: {X_train.shape}, {y_train.shape}")
print(f"Validation set size: {X_val.shape}, {y_val.shape}")
print(f"Test set size: {X_test.shape}, {y_test.shape}")


model = MLPClassifier_MultiLabel(
    learning_rate=0.001,
    activation_function='sigmoid',
    optimizer='sgd',
    hidden_layers=[128,64, 32],
    neurons_per_layer=[128,64, 32],
    batch_size=32,
    epochs=1000,
    threshold = 0.39
)

model.fit(X_train, y_train)
train_predictions = model.predict(X_train)
val_predictions = model.predict(X_val)

val_metrics = model.evaluate(X_val, y_val)
print(f'Validation Metrics - Accuracy: {val_metrics[0]:.4f}, Hamming Loss: {val_metrics[1]:.4f}, '
      f'Precision: {val_metrics[2]:.4f}, Recall: {val_metrics[3]:.4f}, F1-Score: {val_metrics[4]:.4f}')

test_metrics = model.evaluate(X_test, y_test)
print(f'Test Metrics - Accuracy: {test_metrics[0]:.4f}, Hamming Loss: {test_metrics[1]:.4f}, '
      f'Precision: {test_metrics[2]:.4f}, Recall: {test_metrics[3]:.4f}, F1-Score: {test_metrics[4]:.4f}')


import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

def class_wise_performance_analysis(X, y_true, class_labels, model):
    y_pred = model.predict(X)
    class_performance = {}

    for i, class_label in enumerate(class_labels):
        precision = precision_score(y_true[:, i], y_pred[:, i], zero_division=1)
        recall = recall_score(y_true[:, i], y_pred[:, i], zero_division=1)
        f1 = f1_score(y_true[:, i], y_pred[:, i], zero_division=1)

        class_performance[class_label] = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'support': np.sum(y_true[:, i])  
        }
    
    for class_label, metrics in class_performance.items():
        print(f"Class: {class_label}")
        print(f"  Precision: {metrics['precision']:.4f}, Recall: {metrics['recall']:.4f}, F1-Score: {metrics['f1_score']:.4f}, Support: {metrics['support']}")
        print("--------------------------------------------------")
    
    return class_performance

class_labels = list(unique_labels)  
class_performance = class_wise_performance_analysis(X_val, y_val, class_labels, model)


# 3 MLP regression ===========================================

# 3.1 Data Preprocessing ------------------------------


csv_path = os.path.join(current_dir, '..', '..', 'data', 'interim', 'HousingData.csv')
data3 = pd.read_csv(csv_path, low_memory=False)

data3.fillna(data3.mean(), inplace=True) 
print(data3.describe())

plt.figure(figsize=(8,6))
plt.hist(data3['MEDV'], bins=30, color='c', edgecolor='black')
plt.title('Distribution of MEDV (Housing Prices)')
plt.xlabel('MEDV ($1000s)')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()

num_cols = data3.columns.tolist()

plt.figure(figsize=(16, 12))
for i, column in enumerate(num_cols):
    plt.subplot(4, 4, i + 1)
    plt.hist(data3[column], bins=30, color='c', edgecolor='black')
    plt.title(f'Distribution of {column}')
    plt.xlabel(column)
    plt.ylabel('Frequency')
    plt.grid(True)

plt.tight_layout()
plt.show()

X = data3.drop(columns=['MEDV'])
y = data3['MEDV']

X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42) # (15% of original data3)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# normalizer = MinMaxScaler()
# X_train_normalized = normalizer.fit_transform(X_train)
# X_val_normalized = normalizer.transform(X_val)
# X_test_normalized = normalizer.transform(X_test)

print(X_train.shape)
print(y_train.shape)
print("---------------")
print(X_test.shape)
print(y_test.shape)
print("---------------")
print(X_val.shape)
print(y_val.shape)

# 3.2  MLP regression ---------------------
y_train = y_train.values if hasattr(y_train, 'values') else y_train
y_test = y_test.values if hasattr(y_test, 'values') else y_test

mlp = MLPRegressor(learning_rate=0.001, activation_function='sigmoid', optimizer='fullbatch_gd', hidden_layers=[64, 32], epochs=500, batch_size=64)
mlp.fit(X_train, y_train)
mlp.gradient_check(X_train, y_train)

plt.plot(mlp.loss_history)
plt.title('Loss over epochs')
plt.xlabel('Epochs')
plt.ylabel('MSE Loss')
plt.grid(True)
plt.show()

predictions = mlp.predict(X_test).reshape(-1)
mse_test = np.mean((predictions - y_test.reshape(-1)) ** 2)
print(f'Test MSE: {mse_test:.4f}')

train_metrics = mlp.evaluate(X_train, y_train)
test_metrics = mlp.evaluate(X_test, y_test)

print("Train Metrics:", train_metrics)
print("Test Metrics:", test_metrics)

# 3.4 Best model parameters

y_train = y_train.values if isinstance(y_train, pd.Series) else y_train
y_val = y_val.values if isinstance(y_val, pd.Series) else y_val
y_test = y_test.values if isinstance(y_test, pd.Series) else y_test

mlp = MLPRegressor(learning_rate=0.001, activation_function='sigmoid', optimizer='fullbatch_gd', hidden_layers=[128,64], epochs=500, batch_size=64)
mlp.fit(X_train, y_train)

plt.plot(mlp.loss_history)
plt.title('Loss over epochs')
plt.xlabel('Epochs')
plt.ylabel('MSE Loss')
plt.grid(True)
plt.show()

predictions = mlp.predict(X_val).reshape(-1)
mse_val = np.mean((predictions - y_val.reshape(-1)) ** 2)
print(f'Val MSE: {mse_val:.4f}')

train_metrics = mlp.evaluate(X_train, y_train)
test_metrics = mlp.evaluate(X_test, y_test)
val_metrics = mlp.evaluate(X_val, y_val)

print("Train Metrics:", train_metrics)
print("Test Metrics:", test_metrics)
print("Validation Metrics:", val_metrics)


# 3.5,3.6


# 4 Auto Encoders ====================================

# 4.1 implementation

csv_path = os.path.join(current_dir, '..', '..', 'data', 'interim', 'new_spotify.csv')
data4 = pd.read_csv(csv_path, low_memory=False)

X = data4.drop(columns=['track_id', 'artists', 'album_name', 'track_name', 'track_genre']) 
y = data4['track_genre'] 

X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)  # 15% of original data4

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print(f"Training set shape: {X_train.shape}, {y_train.shape}")
print(f"Validation set shape: {X_val.shape}, {y_val.shape}")
print(f"Test set shape: {X_test.shape}, {y_test.shape}")

# 4.2 Train the autoencoder--------------------------
input_dim = X_train.shape[1]
latent_dim = 3
autoencoder = AutoEncoder(input_dim, latent_dim)

autoencoder.fit(X_train)

loss = autoencoder.get_reconstruction_loss(X_val)
print(f"Reconstruction loss on validation set: {loss:.4f}")

encoded_X_train = autoencoder.encode(X_train)
encoded_X_val = autoencoder.encode(X_val)
encoded_X_test = autoencoder.encode(X_test)

print(f"Encoded training set shape: {encoded_X_train.shape}")
print(f"Encoded validation set shape: {encoded_X_val.shape}")
print(f"Encoded test set shape: {encoded_X_test.shape}")


# 4.3 AutoEncoder + KNN ------------------------------
knn = KNN(k=5, distance_metric='manhattan')
knn.fit(encoded_X_train, y_train) 

y_val_pred = knn.predict(encoded_X_val)

metrics_knn = Metrics(y_val.to_numpy(), y_val_pred)  # Convert y_val to NumPy array if necessary
print("KNN on Reduced Data:")
print(f"Accuracy: {metrics_knn.accuracy():.4f}")
print(f"Precision: {metrics_knn.precision():.4f}")
print(f"Recall: {metrics_knn.recall():.4f}")
print(f"F1 Score: {metrics_knn.f1_score():.4f}")