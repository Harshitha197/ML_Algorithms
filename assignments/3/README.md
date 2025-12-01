# SMAI -----  Assignment-3

## 2 --- MLP classification
### 2.1 

Data Analysis:
    
![Data analysis](./figures/da_2.1.png)

Distribution of Labels:
![Data analysis](./figures/da_2.1_2.png)

### 2.2 Model Building

Implemented methods for forward propagation, backpropagation, training,
early stopping, as well as methods for fitting and predicting data. 

Gradient checking was done and calculated accuracy by taking some samples
data.

### 2.3,2.4 Hyper parameter tuning using W and B
Done W and B and found out the best parameters

[W and B on MLP classification](https://wandb.ai/harshithasaisri197-international-institute-of-informatio/MLP-hyperparameter-tuning-FINAL?nw=nwuserharshithasaisri197)
Best parameters

![Best](./figures/best_2.3.png)

### 2.5 Analyzing Hyperparameter Effects

![Best](./figures/nl_2.5.png)

![Best](./figures/2.5_2.png)

![Best](./figures/2.5_bs.png)

Observations:
1. Non-linearity: The choice of activation function significantly affects the convergence speed and final loss. ReLU typically leads to faster convergence compared to sigmoid or tanh.
2. Learning Rate: Learning rates between 0.001 and 0.05 provided stable convergence, while too high learning rates can cause instability and early stopping.
3. Batch Size: Smaller batch sizes provide more frequent parameter updates and faster convergence, but may be noisier. Larger batch sizes, although slower, offer more stable learning.

### 2.6 - MultiLabel classification

![Best](./figures/2.6.png)

### 2.7 - Analysis

![Best](./figures/2.7.png)

1. Classes like "beauty," "food," and "sports":
   - High recall (0.92-1.00): Good at finding most true positives
   - Low precision (0.31-0.36): Many false positives
   - Model over-predicts these classes

2. Classes like "books," "home," "clothing," "electronics," and "furniture":
   - Perfect precision (1.00): No false positives
   - Zero recall (0.00): Fails to identify any true positives
   - Model under-predicts or never predicts these classes
   - Precision of 1.00 is misleading due to lack of predictions

Overall, the model shows imbalanced performance across different classes, suggesting potential issues with class imbalance or feature representation in the dataset.

## 3 -MLP Regression
### 3.1 Data Preprocessing

![Best](./figures/3.1_op.png)

![Best](./figures/3.1_in.png)


### 3.2,3.3 model building and W and B
[W and B on MLP regression](https://wandb.ai/harshithasaisri197-international-institute-of-informatio/mlp-regression-Final?nw=nwuserharshithasaisri197)


![Best](./figures/3.2.png)

![Best](./figures/loss_over_epochs_3.2.png)

### 3.4 Evaluating model 
![Best](./figures/best_model_3.4.png)
![Best](./figures/3.2.png)

Here I assessed the performance of best model through hyperparameter tuning 
and evaluated metrics.

### 3.5 MSE vs BCE

![mse vs bce](./figures/bce_mse_3.5.png)

BCE performs well 

## 4 -Auto Encoders

### 4.1 

Implemented autoencoder implementation from scratch and it has 
3 methods
• The initialisation method which initialises the model
• The fit method which trains the model
• The get latent method which will return the reduced dataset. 

### 4.2,4.3 Train autoencoder, AE +KNN

![fig](./figures/4.3.png)

### 4.4 - MLP classification can be done with hyperparameters using MLP class.