# SMAI -----  Assignment-5

## 2 --- KDE
### 2.1 

Data Analysis:
    
![Data analysis](./figures/2.1_data.png)
![Data analysis](./figures/2.1_2d.png)
![Data analysis](./figures/2.1_3d.png)

### 2.2 and 2.3

### GMM with Two Components:
- **Two Clusters**: With only two components, the GMM splits the data into two broad clusters.
- **Result**: The model captures the general density but may underfit, especially with the large diffused circle, as it forces a simplistic two-Gaussian representation.


![Data analysis](./figures/gmm_2.png)
![Data analysis](./figures/gmm_4.png)
![Data analysis](./figures/gmm_8.png)


### Increasing Components in GMM:
- **More Components**: Adding more components allows the GMM to model finer details by better approximating complex shapes.
- **Trade-off**: Higher component counts improve flexibility but risk overfitting, capturing noise instead of just structure.


![Data analysis](./figures/gmm_d2.png)
![Data analysis](./figures/gmm_d4.png)
![Data analysis](./figures/gmm_d8.png)


Both KDE and GMM effectively capture the underlying structure of the data but offer unique approaches:
- KDE emphasizes *continuous density estimation*.
- GMM emphasizes *clustering through distinct components*.



## 3 - HMM


![Best](./figures/features_0.png)

![Best](./figures/spectrogram_0.png)

The visible patterns in the MFCC heatmap (temporal and frequency-based variations) align with the core strengths of HMMs, which excel at modeling time-dependent sequences. 
These features (and the transitions between them) are what make HMMs a suitable method for speech recognition tasks like digit recognition, where the sequence of phonemes 
and their transitions is key to identifying the spoken digit.

I generate my personal recordings using say_number_prompts.py and split_and_label_numbers.py 
![Best](./figures/hmm_final.png)
 

## 4 - RNNs

### 4.1
### 4.1.1

I generated a dataset of binary 100k sequences of random bits with lengths varying from 1 to 16 for training. 
Each sequence is paired with a label indicating the count of ‘1‘s in the sequence. This gives 100k (sequence,
count) pairs.

![Best](./figures/4.1.1_data.png)

### 4.1.2

![Best](./figures/4.1.2.png)

### 4.1.3

![Best](./figures/4.1.3.png)

### 4.1.4

![Best](./figures/4.1.4.png)


** MAE Trend:** The error (MAE) is low for short sequences but starts increasing around length 8, rising sharply for longer sequences.

** Train/Test Split (Red Line):** The red dashed line at length 16 separates in-distribution (training range) from out-of-distribution (OOD) sequences.

** In-Distribution vs. OOD:**

In-distribution (1–16): MAE is low, averaging 0.094.
Out-of-Distribution (17–32): MAE increases significantly, averaging 1.836, as the model struggles with longer, untrained sequences.

In conclusion,
The model was trained on sequences up to length 16, so it struggles with the longer sequences (17–32) where it has not learned how to generalize effectively.


### 4.2

![Best](./figures/4.2.png)

