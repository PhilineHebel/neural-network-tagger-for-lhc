## The ROC curve 
The ROC curve is a measure of how effective a neural network is at differentiating between signal and bachground. It compares the True Positive Rate (TPR) - so the fraction of true positive signals to total number of signals - to the False Positive rate (FPR) - the fraction of background falsely interpreted as signal to the total number of background. 
The threshold is decreased at each step, leading to an increase of both true positives and false positives. If the Area Under Cureve (AUC) is greater than 0.5, the neural network is better at differentiating between signal and background compared to random guessing. 

The ROC curve obtained from the implemented neural network can be seen below.

![ROC curve](plots/ROC_377epochs.png)
*Figure: ROC curve displaying the True Positive Rate (TPR) vs the False Positive Rate (FPR) for different thresholds. The diagonal dashed orange line shows the ratio for random guessing.*

Naturally, the ROC curve can only be obtained from simulated data, since the truth value needs to be known. The validation split from the Monte Carlo simulated data in the `pythia.csv` file was used. \
From this plot it can be seen that the employed model is able to discern signal from background with a certain accuracy.

## Purity versus threshold 
A different method to quantify the efficiency of a machine learning model is by observing the purity of a sample at different thresholds. \
The purity is defined as $$\text{purity} = \frac{S}{S+B} ,$$ 
where $S$ is the number of selected signals and $B$ the number of selected background. \
The purity with respect to threshold can be seen below.

![Purity vs threshold](plots/Purity_vs_thr_488epochs.png)
*Figure: Purity of the validation split for different thresholds. The horizontal dashed line gives the purity for random guessing as a reference.*

Generally, a higher threshold will increase the purity with the cost of a smaller amount of selected signals. When trying to make a certain feature - like the large-R jet mass maximum at the vector boson mass - more distinct both a large amount of selected signals and a high purity are of importance. The threshold needs to be chosen accordingly, such that the sample is not too small to give a general distribution and that the purity is significantly greater compared to the baseline purity of the sample. \
The True Positive Rate (TPR $= \epsilon_S$) increases for a smaller threshold, as can be seen here:

![TPR vs threshold](plots/TPR_vs_thr.png)
*Figure: True Positive Rate (TPR $ = \epsilon_S$) plotted against threshold. A smaller threshold will give a larger TPR.*

The final mass spectrum was observed for different true positive rates and the clearest maximum at the vector boson masses was found for a TPR of $\epsilon_S = 0.7$. This corresponds to a threshold of $t* = 0.517$. 