#%%
# HOUSEKEEPING

# Jax stuff
import jax.numpy as np
from jax import grad, jit, vmap, random, value_and_grad
from jax.experimental import stax, optimizers
from jax.experimental.stax import Dense, Relu, Conv, Softmax, Flatten, BatchNorm
from jax.nn.functions import softmax

# Rlax
from rlax._src.multistep import discounted_returns

# Custom functions
import utils
from loss_funs import policy_gradient_loss_external, policy_and_entropy_loss

# General
import time
import matplotlib.pyplot as plt
import numpy as onp

# Custom environment
# Might need a slightly different assignment based on folder structure!
from Maze.EmptyRooms import EmptyRooms

# Plotting
import matplotlib.pyplot as plt

#%% Set up environment

env_size = (11,11)
env = EmptyRooms(size=env_size)
plt.imshow(env.reset())

# %%

# initialise RNG
key = random.PRNGKey(1)

# Settings
batch_size = 1 # one state at a time
hidden_size = 64
out_size = 4

# Conv layer:
filters = 4
filter_shape = (2,2)
stride = (1,1)
padding = 'SAME'

# Initialize the network: Conv(16,3,1) -> FC(64) -> FC(policy output)
init_fun, policy = stax.serial(Conv(filters,filter_shape,stride),Relu,Flatten,Dense(hidden_size),Relu,Dense(out_size))
#init_fun, policy = stax.serial(Dense(hidden_size),Relu,Dense(out_size))

# Initialize the parameters and optimizer
eta = 1e-3 # learning rate
_, params = init_fun(key, (1,11,11,1))
#_, params = init_fun(key, (batch_size, 4))
opt_init, opt_update, get_params = optimizers.adam(eta)
opt_state = opt_init(params)

# Get loss function
#loss_fun = policy_gradient_loss_external(policy)
loss_fun = policy_and_entropy_loss(policy)

#%%

# Test batch:
x = np.array(np.zeros((1,11,11,1)))
y = policy(params,x)

# %% 

# TRAINING LOOP

num_episodes = 4000
batch_size = 10
discount = 0.99

batch_states = []
batch_rewards = []
batch_actions = []
batch_count = 0

episode_returns = []
episode_steps = []
steps = 0
start_time = time.time()

for e in range(num_episodes):
    
    # Restart environment
    state = env.reset()
    state = np.expand_dims(np.array(state.astype(np.float32)),-1)
    done = False
    steps = 0

    states = []
    rewards = []
    actions = []

    while not done:
        # Observe, make choice, save transition
        logits = policy(params,np.expand_dims(state,0))
        key,subkey = random.split(key)
        action = random.categorical(subkey,logits)

        new_state, r, done, _ = env.step(action[0])
        new_state = np.expand_dims(np.array(new_state.astype(np.float32)),-1)
        
        steps += 1
        if steps >= 100:
            done = True
        states.append(state)
        actions.append(action)
        rewards.append(r)

        state = new_state

        # If epsiode terminated add to batch
        if done:
            MC_returns = discounted_returns(np.array(rewards),discount * np.array(np.ones(len(rewards),dtype=np.float32)),np.array(np.zeros(len(rewards),dtype=np.float32)))
            batch_states.extend(states)
            batch_actions.extend(actions)
            batch_rewards.extend(list(MC_returns - MC_returns.mean()))
            episode_returns.append(np.sum(rewards))
            episode_steps.append(steps)
            batch_count += 1

            if e % 100 == 0:
                batch_time = time.time() - start_time
                print("Batch {} | T: {:0.2f} | REWARD: {:0.2f} |".format(e, batch_time, episode_returns[e]))
                start_time = time.time()

        # If batch full, do backward pass
        if batch_count == batch_size:

            # Average policy gradient over batches
            # Here comes the tricky bit
            batch_states = np.array(batch_states)
            batch_actions = np.array(batch_actions).squeeze()
            batch_rewards = np.array(batch_rewards)
            batch_rewards = batch_rewards

            #loss = loss_fun(params,batch_states,batch_actions,batch_rewards)
            grads = grad(loss_fun)(params,batch_states,batch_actions,batch_rewards)
            opt_state = opt_update(0,grads,opt_state)
            params = get_params(opt_state)

            batch_states = []
            batch_actions = []
            batch_rewards = []
            batch_count = 0

            

# %%

plt.plot(range(len(episode_returns)),episode_returns)

# %%
