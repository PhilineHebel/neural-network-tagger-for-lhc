import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.preprocessing import StandardScaler
from data_exercise_template import *
from train_MLP_PH import *
from test_performance_PH import *

thr = thr_selected[0]
ATLAS_events = load_events_csv("jets.csv")

#------------------
# Scores of data
# -----------------

x_real = np.array([feature_vec(e) for e in ATLAS_events])
x_real_std = scaler.transform(x_real)  # standardize? -> otherwise not probabilities
# do I need to extract the leading jets?
#leading_jets = np.zeros(len(ATLAS_events))



model.eval()
with torch.no_grad():
    probs = model(torch.from_numpy(x_real_std).float()).numpy().squeeze()
    #are these probabilities? ReLu function and standardization

# ------------------
# Find mass values (all, cuts, nn)
# ------------------

all_masses = []
sel_masses_cuts = []
sel_masses_nn = []

#--------------------
# Cuts (definded)
#--------------------
min_pt_j  = 250.0 # min pT for jet
min_pt_l  = 50.0 # min pT for lepton
min_dphi  = 2.4  # radians
eta_j_max = 2.0  # max eta for jet

def pass_cuts(e: Event):
        j = e.leading_jet()
        l = e.leading_lepton()
        if (j is None) or (l is None):
            return False
        return (
            (j.pt >= min_pt_j) and
            (l.pt >= min_pt_l) and
            (dphi(j.phi, l.phi) >= min_dphi) and
            (abs(j.eta) <= eta_j_max)
        )

for i,e in enumerate(ATLAS_events):
    j = e.leading_jet(); l = e.leading_lepton()
    if (j is None) or (l is None): #selects events that have both a jet and a lepton 
        continue 
    all_masses.append(j.m)
    if pass_cuts(e):
        sel_masses_cuts.append(j.m)
    if probs[i] >= thr:
        sel_masses_nn.append(j.m)

#------------------
# plot masses spectra
#-----------------
def mass_hist():
    bins = 40
    rng  = (60, 140)
    fig, ax = plt.subplots(figsize=(5,4))
    ax.hist(all_masses,      bins=bins, range=rng, density=True, histtype="step", label="All data")
    ax.hist(sel_masses_cuts, bins=bins, range=rng, density=True, histtype="step", label=f"Cuts")
    ax.hist(sel_masses_nn, bins=bins, range=rng, density=True, histtype="step", label=f"Neural Network")
    ax.set_xlabel("Large-R jet mass [GeV]"); ax.set_ylabel("Density")
    ax.set_title("Data: jet mass spectra"); ax.legend(); plt.tight_layout()
    
    fname = f"plots/Mass_histogram_{epochs}epochs_BCE_Loss.png"
    fig.savefig(fname)
    print("saved", fname)

mass_hist()