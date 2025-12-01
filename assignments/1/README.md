# Assignment 1 Report
### K-Nearest Neighbours
I observed that,
catergorical values do not impact much to predict the target variable i.e., track genre
so I considered only numerical attributes and Normalise to get uniformity.
Performance across metrics:
All four metrics (Accuracy, Precision, Recall, and F1 Score) show similar trends for both Euclidean and Manhattan distances.
In all cases, the Manhattan distance consistently outperforms the Euclidean distance.
For this particular dataset and classification task, using Manhattan distance with a k value around 15-20 seems to provide the best performance across all metrics.