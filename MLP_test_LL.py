
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
import numpy as np
from data_exercise_template import * 
from sklearn.preprocessing import StandardScaler


#------------ Feature engineering -------------------

def feature_vec(e: Event):
    j = e.leading_jet()
    l = e.leading_lepton()
    d_phi = dphi(j.phi, l.phi)
    d_R = np.sqrt((j.eta - l.eta)**2 + d_phi**2)

    feat_vec = np.array(( j.pt, j.eta, j.phi, l.pt, l.eta, 
                        l.phi, d_phi, d_R, j.pt / l.pt, 
                        (j.pt - l.pt) / (j.pt + l.pt) ))

    return feat_vec

#------------- Load, split and shuffle training data -----------------

MC_data = load_events_csv('pythia.csv')                     # gives a list of all the events (instances of class Event)

MC_data_shuffled = MC_data.copy()
np.random.seed(42)                                          # do we need this? suggested by my AI friend 
np.random.shuffle(MC_data_shuffled)                         # shuffle the events

splitter = int(len(MC_data)*0.6)

X_train_events = MC_data_shuffled[:splitter]                                # split the data 
X_val_events   = MC_data_shuffled[splitter:]

X_train = np.array([feature_vec(e) for e in X_train_events])
X_val   = np.array([feature_vec(e) for e in X_val_events])

# find the respective truth values

Y_train = np.array([e.leading_jet().truth for e in X_train_events])
Y_val   = np.array([e.leading_jet().truth for e in X_val_events])

#---------------- Standardize ------------------------

# standardize according to (x - mu_train) / sigma_train; can be done with StandardScaler()

scaler = StandardScaler()
scaler.fit(X_train)                                         # compute and store mu_train, sigma_train
X_train_scaled = scaler.transform(X_train)                  # fit training data accordingly (Pythia)
X_val_scaled = scaler.transform(X_val)                      # fit validation data accordingly (Pythia)
# X_test_scaled = scaler.transform(LHC data)  only in task C

#------------ Create Dataset and DataLoader---------------------

class MC_EventData(torch.utils.data.Dataset):
    def __init__(self, x_in, y_in):
        self.x = torch.from_numpy(x_in)
        self.y = torch.from_numpy(y_in)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return [self.x[idx], self.y[idx]]


# Create the training data as a DataLoader Object

mc_event_data = MC_EventData(X_train, Y_train)
train_data = torch.utils.data.DataLoader(mc_event_data, batch_size=100)

#-------------------- Set up the MLP --------------------------

in_dim = 10                 # Number of input dimensions
h1, h2 = 32, 16             # Two hidden layers with h1 and h2 neurons

# Construct the network

model = nn.Sequential(
    nn.Linear(in_dim, h1),
    nn.ReLU(),
    nn.Dropout(p = 0.1),            # randomly zeroes some of the elements of the input tensor with probability p -> not all neurons used -> avoids capturing noise patterns instead of physics signals
    nn.Linear(h1, h2),
    nn.ReLU(),
    nn.Linear(h2, 1),
   # nn.ReLU()  # output prob  -> Is this needed? 
)

# Inspect the network 
print(model)
print("Number of trainable parameters:", sum(p.numel()
      for p in model.parameters() if p.requires_grad))

# Define Loss Function and Optimizer
loss_function = nn.MSELoss()                                            # Mean-squared error
optimizer = torch.optim.SGD(model.parameters(), lr=1e-1, momentum=0.9)  # Stochastic gradient descent

#--------------------- Initialize -----------------------------------




