# SMAI -----  Assignment-2 

## 3 --- Kmeans Clustering
### 3.1 

   Implemented the K-means Clustering Class that replicates the core 
   functionalities of the built-in K-means library, including methods such as fit()
   and predict() and getCost()

   The fit() function trains the K-means model by finding the k optimal
   cluster centroids based on the input data.

   The predict() method assigns a cluster number to each data point based
   on the optimal centroids determined by the fit() function.

   The getCost() method returns the cost of K-Means which is the Within-
   Cluster Sum of Squares (WCSS)

### 3.2
Elbow method
 ![k_means_elbow_method](./figures/elbow_plot_3.2.png)

   from the elbow plot I got **kkmeans1 = 4**
   and then I performed Kmeans clustering on the dataset using the
   number of clusters as kkmeans1 and printed WCSS value.


## 4 ---  Guassian mixture models
### 4.1 

   Implemented GMM class which includes methods like fit(),getLikelihood()
   I got faced with numerical underflow error as I got Nan values 

### 4.2

   My GMM() class worked after I add logarithms at appropriate places wherever
   needed as logarithms have ability to handle small probabilities especially 
   in high dimensional data.

   AIC and BIC were computed for each value of k using the log-likelihood of 
   the model and the number of parameters. Both criteria penalize more complex models 

   AIC = 2* num params - 2* log likelihood
   BIC = log(number of samples) * num params -  2* log likelihood

![gmm_aic_bic](./figures/aic_bic_4.2.png)
![gmm_aic_bic](./figures/aic_bic_4.2_sklearn.png)

   For my GMM class and Sklearn gmm I got **kgmm =1**

## 5 --- PCA
### 5.1 

   Implemented PCA class to perform dimensionality reduction and evaluate 
   reconstruction errors.

### 5.2 

   2D PCA: Reduced data to 2 dimensions, transformed, and reconstructed it. 
   The reconstruction error was calculated to assess the quality of the reduction.
   3D PCA: Reduced data to 3 dimensions, transformed, and reconstructed it. 
   The reconstruction error was also calculated.
![reconstruction Error](./figures/recon_5.2.png)
![2D scatter plot](./figures/2d_pca_5.2.png)
![3D scatter plot](./figures/3d_pca_5.2.png)


### 5.3
Data Analysis 
   PCA Axes: Principal components (PCs) represent directions of maximum variance. 
   PC1 captures the most variance, followed by PC2 and PC3.

   Plots:
   2D Plot: Look for visible clusters or groups of points.
   3D Plot:Provides additional perspective for identifying clusters or patterns.

   Estimating **K2 = 3**


## 6 --- PCA + Clustering
### 6.1 

   Perform K-means clustering on the dataset using the number of clusters
   estimated from the 2D visualization of the dataset (k2 )

![kmeans clustering on 2d](./figures/kmeans_k2_6.1.png)

   Centroids: The centroids of the clusters are displayed in the plot.
   Cluster Labels: Each point in the 2D data is assigned to one of the 3 clusters.

### 6.2
   PCA Performed:
   Number of Components: Initial reduction to 20 components.
   Explained Variance Ratio: Visualized using a Scree Plot, indicating the proportion of 
   variance explained by each component.
   Optimal Number of Dimensions: Chosen as 5 based on the Scree Plot.

![ScreePlot](./figures/screeplot_6.2.png)
![Elbowmethod](./figures/elbow_method_reduced_6.2.png)

### 6.3 

   Perform GMMs on the dataset using the number of clusters estimated from the 2D visualization (k2 )
![gmm_k2](./figures/gmm_k2_6.3.png)

### 6.4

   PCA Reduction: Applied as before to reduce data to 5 dimensions.
   Evaluation Metrics: BIC (Bayesian Information Criterion) and AIC (Akaike Information Criterion) are computed for each k.
![aic_bic](./figures/aic_bic_6.4.png)

   From the above visualizations,
   BIC and AIC vs Number of Clusters: Plots showing the variation of BIC and AIC with different numbers of clusters.
   Optimal Clusters: Lines indicating the optimal number of clusters based on BIC and AIC are included in the plot

   **kgmm3 =1**

## 7 --- Clustering Analysis 
### 7.1 

   K-Means Cluster Analysis
   Clusters Tested:

   **kkmeans1: 4 clusters**
   **k2: 3 clusters**
   **kkmeans3: 6 clusters**

![Kmeans comparision](./figures/best_kmeans_7.1.png)

   I observed that for both WCSS and Silhoutte score kkmeans3 = 6 is best from the plot 

### 7.2

   GMM Cluster Analysis
   Clusters Tested:

   **kkmeans1: 1 cluster**
   **k2: 3 clusters**
   **kkmeans3: 1 cluster**

![GMM comparision](./figures/best_gmm_7.2.png)

   Log-Likelihood vs Number of Clusters: Plots the log-likelihood against the number of clusters 
   to visualize how model fit changes with different cluster numbers

### 7.3

![kmeans Vs Gmm](./figures/gmm_vs_kmeans.jpeg)

   From the plot I found that Silhoutte score is higher for kmeans = 6

## 8 --- Hirearchial Clustering
### 8.1

   Linkage Methods Tested:

   Single
   Complete
   Average
   Ward (with Euclidean distance only)

   I plotted Dendrograms for each combination of linkage method and distance metric.
   and I found that Best Linkage Method:

   Ward Linkage with Euclidean Distance was chosen based on visualization and suitability.

![Dendrograms](./figures/single_e_8.1.png)

![Dendrograms](./figures/single_cb_8.1.png)

![Dendrograms](./figures/comp_e_8.1.png)

![Dendrograms](./figures/comp_cb_8.1.png)

![Dendrograms](./figures/avg_e_8.1.png)

![Dendrograms](./figures/avg_cb_8.1.png)

![Dendrograms](./figures/ward_e_8.1.png)

### 8.2,8.3

   I Applied Hirearchial Clustering using fcluster() to obtain clusters from the dendrogram with 
   kbest1 (6 clusters) and kbest2 (3 clusters).
   K-Means Clustering: Performed with kbest1 (6 clusters).
   GMM Clustering: Applied with kbest2 (3 clusters).

   Performed visualization :
   Four scatter plots comparing clusters from Hierarchical Clustering, K-Means, and GMM on the 2D PCA-reduced data.

![comparision](./figures/comparision_8.3.png)

   I also calculated Silhoutte scores:
   Silhouette Score for Hierarchical Clustering (kbest1=6): 0.0333
   Silhouette Score for Hierarchical Clustering (kbest2=3): 0.0320

   Silhouette Score for K-Means (k=6): 0.0463
   Silhouette Score for GMM (k=3): 0.0308

   I also Analyzed and reported the number of samples in each cluster for Hierarchical Clustering, 
   K-Means, and GMM to understand the distribution of data points.


## 9 --- Nearest Neighbour Search
### 9.1 ,9.2

   I encoded categorical values and numerical features were normalised and visualised scree plot
![scree_plot](./figures/screeplot_9.1.png)

   For the previously done spotify data set my best {k,dist metrics} pair is {25,"Manhattan"}.
   So, KNN with k=25 and Manhattan distance was applied to both PCA-reduced and original datasets.

![results](./figures/comp_9.2.png)
   
   
   Here I calculated accuracy,precision,recall and F1 score for both PCA+KNN results and Original Dataset

   Inference Time plot:
![inf_time](./figures/inference_time_9.2.png)

  Dimensionality reduction with PCA achieves notable improvements in inference time, making the model more efficient. 
  However, this comes with a trade-off in classification performance. Future work should focus on optimizing the balance 
  between dimensionality reduction and model accuracy, potentially through techniques such as feature selection or 
  advanced dimensionality reduction methods.