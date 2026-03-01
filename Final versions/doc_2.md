## The ROC curve 
The ROC curve is a measure of how effective a neural network is at differentiating between signal and bachground. It compares the True Positive Rate (TPR) - so the fraction of true positive signals to total number of signals - to the False Positive rate (FPR) - the fraction of background falsely interpreted as signal to the total number of background. 
The threshold is decreased at each step, leading to an increase of both true positives and false positives. If the Area Under Curve (AUC) is greater than 0.5, the neural network is better at differentiating between signal and background compared to random guessing. 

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

## Jet masses

To identify whether a jet originates from a hadronic vector boson decay $V \rightarrow q\bar{q}$ or from QCD background, we can look at the Large-R jet mass distribution. In the case of hadronic vector boson decay, the two quarks are collimated as one fat jet. Hence, we expect a peak around the masses of the $W$- and $Z$-bosons (80 and 91 GEV, respectively) in the jet mass distribution, which should sit on a falling background of QCD jets. \
This is exactly the strucure we can see in the histogram below.  

![Jet mass spectra](plots/Mass_histogram_488epochs.png)
*Figure: Jet mass spectra for the original data (blue), cut-based selection (orange) and NN selection (green).*

When taking all data from `jets.csv` into account, the mass spectrum is mostly flat until approx. 105 GEV, and the peak
around the vector boson masses is only slightly visible. After applying the cuts $p_T(l) \geq 50$ GeV, $p_T(j) \geq 250$ GeV and $\Delta \phi (j,l) \geq 2.4$, we see a more enhanced peak and a reduced QCD background. \
After applying the neural network, we can observe a slight improvement to the cuts, as the peak around ~ 85 GeV gets somewhat more enhanced. Even though the improvement is small, this can be interpreted as successful learning of the NN. 

## MC purities 

To be able to judge the effectiveness of the NN, i.e. if it is "better" than the simple cuts for our purpose, we should compare the purities for NN and cut-based selections of `pythia.csv`. \
The results are: $$\text{purity NN: }0.577 \quad \quad \quad  \text{purity cuts: } 0.526$$ From this it can be argued that due to the improvement in the purity is the use of the NN is justified. 

# Adapting the Neural Network 

In the next step, the neural network has been changed by widening to: 10 $\rightarrow$ 64 $\rightarrow$ 32 $\rightarrow$ 1. The effects are discussed and illustrated below. All in all, the imporvements to ROC, AUC and purity are only marginal. However, the early stopping set in at 350, as compared to 488 with the original NN.  

## The ROC curve

Widening the NN changed the ROC curve only marginally, as shown in the figure below. It seems to be a bit more bulged in the region of FPR 0.6 - 0.7, but that cannot be clearly seen. The AUC improved marginally to 0.677 (vs. 0.676 with the original NN). 

![ROC new NN](plots/ROC_350epochs.png)
*Figure: ROC curve and AUC for the adapted NN. A marginal improvement to the AUC can be observed.*

## Purity versus threshold 

Widening the NN as described leads to a higher purity vs. threshold between the scores of $t = 0.7$ to $t = 0.8$. Instead of the decrease that is observed with the original NN close to $t = 0.8$, one can now see an increase in this t-region. However, this does not seem to have any significant influence for our purposes, as the working point was again chosen as $t* = 0.517$, with the same TPR as before. The purity vs. threshold curve as obtained with the adapted NN is illustrated in the figure below. 

![PvT new NN](plots/Purity_vs_thr_350epochs.png)
*Figure: Purity vs. threshold for the adapted NN. An increase in purity is observed for thresholds between $t = 0.7$ and $t= 0.8$ compared to the original NN.*


## MC purities 

Comparing the purities of the orignal NN, the adapted NN and the cuts: $$\text{purity original NN: }0.577 \quad \quad \quad \text{purity adapted NN: }0.578 \quad \quad \quad \text{purity cuts: } 0.526$$ From this it becomes clear that there is an increase in purity when comparing the adapted NN to the original one. As for the AUC, this improvement is small.  