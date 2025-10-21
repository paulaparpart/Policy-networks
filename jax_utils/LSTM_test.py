#%%
# HOUSEKEEPING

# Jax stuff
import jax.numpy as np
from jax import grad, jit, vmap, random, value_and_grad
from jax.experimental import stax, optimizers
from jax.experimental.stax import Dense, Relu

# Custom functions
import utils
#from activation_funs import ReLU
from networks import LSTM
from loss_funs import mse_loss
# (external)
from external import generate_ou_process

# General
import time
import matplotlib.pyplot as plt
import numpy as onp

# %%

# initialise RNG
key = random.PRNGKey(1)

# Settings
steps = 10 # timesteps
batch = 64 # size of batch
hidden = 50 # size of LSTM
eta = 1e-4 # learning rate

# Initialize the network: FC(input) -> Relu -> LSTM -> FC(output) 
init_fun, lstm = stax.serial(Dense(hidden),Relu,LSTM(hidden),Dense(1))

# Initialize the parameters and optimizer
_, params = init_fun(key, (batch, hidden, 1))
opt_init, opt_update, get_params = optimizers.adam(eta)
opt_state = opt_init(params)

# Set loss and update functions:
# Using mean squared error here
loss_fun    = mse_loss(lstm) # returns a function to be called with (params,inputs,targets)
update_fun  = utils.update_fun(loss_fun,opt_update,get_params) # returns a function to be called with (params,inputs,targets,optimizer) 

#%% 
# Robert Lange's OU process scripts:

x_0, mu, tau, sigma, dt = 0, 1, 2, 0.5, 0.1
noise_std = 0.1
num_dims, batch_size = steps, batch  # Number of timesteps in process

num_batches = 1000

train_loss_log = []
start_time = time.time()
for batch_idx in range(num_batches):
    x, x_tilde = generate_ou_process(batch_size, num_dims, mu, tau, sigma, noise_std)
    x_in = np.expand_dims(x_tilde[:, :(num_dims-1)], 2)
    y = np.array(x[:, 1:])
    params, opt_state, loss = update_fun(params, x_in, y, opt_state)
    batch_time = time.time() - start_time
    train_loss_log.append(loss)

    if batch_idx % 100 == 0:
        start_time = time.time()
        print("Batch {} | T: {:0.2f} | MSE: {:0.2f} |".format(batch_idx, batch_time, loss))

plt.plot(train_loss_log)

#%%

# Plot a prediction and ground truth OU process
x_true, x_tilde = generate_ou_process(batch_size, num_dims, mu, tau, sigma, noise_std)
x = np.expand_dims(x_tilde[:, :(num_dims-1)], 2)
y = np.array(x[:, 1:])
preds = lstm(params, x)


x = onp.array(x)
y = onp.array(y)
x_pred = onp.array(preds)

_,ax = plt.subplots(1,1)
ax.plot(range(len(x[0,:])),x[0,:],label="Ground truth")
ax.plot(range(len(x_tilde[0,:])),x_tilde[0,:],label="Noisy")
ax.plot(range(len(x_pred[:,0])),x_pred[:,0],label="Fit")
ax.legend()
