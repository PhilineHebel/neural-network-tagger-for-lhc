
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
import numpy as np
from data_exercise_template import * 
from sklearn.preprocessing import StandardScaler
import copy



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

mc_event_data = MC_EventData(X_train_scaled, Y_train)
train_data = torch.utils.data.DataLoader(mc_event_data, batch_size=100)   

mc_event_val_data = MC_EventData(X_val_scaled, Y_val)
val_data = torch.utils.data.DataLoader(mc_event_val_data, batch_size=100)   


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
loss_function = nn.MSELoss()
# loss_function = nn.BCEWithLogitsLoss()                                           # Mean-squared error
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)  # Stochastic gradient descent


#--------------------- Initialize -----------------------------------

# Fix the number of epocs to run
epochs = 500      # how to set this number

# Set the model random seed for reproducible results
torch.manual_seed(42)

# If we are re-running this frame, the model will already be pre-fitted, so re-init its parameters

for layer in model.children():
   if hasattr(layer, 'reset_parameters'):
       layer.reset_parameters()

# Record the per-epoch loss and accuracy so we can plot it later

losses_train = np.zeros((epochs))
accuracies_train = np.zeros((epochs))

losses_val = np.zeros((epochs))
lowest_loss_val = float('inf')
epochs_w_o_improvement = 0
accuracies_val = np.zeros((epochs))

break_point = epochs

initial_preds = model(mc_event_data.x.float())
initial_loss = loss_function(initial_preds, mc_event_data.y.unsqueeze(1).float())
initial_acc = torch.eq(initial_preds.squeeze(1).round().bool(), mc_event_data.y.bool()).sum()

print(f"Initial Loss: {initial_loss}")
print(f"Initial Accuracy: {initial_acc/len(mc_event_data)} \n")

#-------------------------------- Learning --------------------------------


for epoch in range(epochs):
    model.train()              # set model in training mode to make sure dropout works correctly 
    running_loss_train = 0
    num_correct_train = 0
    total_samples_train = 0
    for i, (inputs, targets) in enumerate(train_data):
        optimizer.zero_grad()
        predictions = model(inputs.float())
        pred_class = (predictions.squeeze(1) > 0)
        loss = loss_function(predictions, targets.unsqueeze(1).float())
        loss.backward()
        optimizer.step()

        running_loss_train += loss.item()
        num_correct_train += torch.eq(predictions.squeeze(1).round().bool(), targets.bool()).sum()
        # num_correct_train += (pred_class == targets.bool()).sum().item()
        total_samples_train += targets.size(0)

    losses_train[epoch] = running_loss_train/len(train_data)
    accuracies_train[epoch] = num_correct_train/total_samples_train

    model.eval()             # now go to evaluation mode 
    running_loss_val = 0
    num_correct_val = 0
    total_samples_val = 0
    with torch.no_grad():    # needed to prevent gradient calc. for more speed / less memory needed for the eval mode 
        for i, (inputs, targets) in enumerate(val_data):
            predictions = model(inputs.float())
            pred_class = (predictions.squeeze(1) > 0)
            loss = loss_function(predictions, targets.unsqueeze(1).float())
            running_loss_val += loss.item()
            num_correct_val += torch.eq(predictions.squeeze(1).round().bool(), targets.bool()).sum()
            # num_correct_val += (pred_class == targets.bool()).sum().item()
            total_samples_val += targets.size(0)

        loss_epoch = running_loss_val/len(val_data)
        losses_val[epoch] = loss_epoch
        
        if loss_epoch < lowest_loss_val:
            lowest_loss_val = loss_epoch
            epochs_w_o_improvement = 0
            best_epoch = copy.deepcopy(model.state_dict())     # to keep the best epoch 
        else: 
            epochs_w_o_improvement += 1    
        
        accuracies_val[epoch] = num_correct_val/total_samples_val

        if epochs_w_o_improvement >= 500:    
            print(f'Early stopping at epoch {epoch}.')
            break_point = epoch 
            break

model.load_state_dict(best_epoch)         # we want to set the state to the one of the best epoch 


# Evaluating the model
# Plot the Loss and Accuracy History.
# How do we know if we trained for long enough?
fig, (ax1, ax2) = plt.subplots(1,2)
ax1.plot(range(break_point), losses_val[:break_point], label="Loss validation")
ax1.plot(range(break_point), losses_train[:break_point], label="Loss training")
ax2.plot(range(break_point), accuracies_val[:break_point], label="Accuracy validation")
ax2.plot(range(break_point), accuracies_train[:break_point], label="Accuracy training")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("BCE with logits Loss")
ax2.set_ylabel("Accuracy")
ax1.legend()
ax2.legend()
plt.show()

#%%
#-------------------------------- Test performance ----------------------------------------------

# --- Get model scores (probabilities) on the test set
model.eval()
with torch.no_grad():
    probs = model(torch.from_numpy(X_val_scaled).float()).numpy().squeeze()

scores_background = np.array([p for p,y in zip(probs, Y_val) if y == 0])
scores_signal = np.array([p for p,y in zip(probs, Y_val) if y == 1])



# Plot the histograms
plt.hist(scores_background, density=True, log=False)
plt.title('Background')
plt.xlabel(r'score')
plt.ylabel(r'probability density')
plt.show()

plt.hist(scores_signal, density=True, log=False)
plt.title('Signal')
plt.xlabel(r'score')
plt.ylabel(r'probability density')
plt.show()


