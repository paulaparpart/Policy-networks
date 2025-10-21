#%%
# HOUSEKEEPING

# Jax stuff
import jax.numpy as np
from jax import grad, jit, vmap, random, value_and_grad
from jax.experimental import stax, optimizers
from jax.experimental.stax import Dense, Relu, Conv, Softmax, Flatten, BatchNorm, Sigmoid
from jax.nn.functions import softmax
from jax.nn.initializers import normal

# Rlax
from rlax._src.multistep import discounted_returns

# Custom functions
from utils import *
from networks import LSTM

# General
import time
import matplotlib.pyplot as plt
import numpy as onp
from collections import namedtuple
import copy

# Custom environment
from Maze.EmptyRooms import EmptyRooms

# Plotting
import matplotlib.pyplot as plt

# Enable NaN check for debugging
from jax.config import config
config.update("jax_debug_nans", True)

#%% Set up environment

env_size = (7,7)
env = EmptyRooms(size=env_size)
plt.imshow(env.reset())

#%% Define named tuples

LearnerState = namedtuple('LearnerState', ('theta','opt_state','core_state'))
MetaLearnerState = namedtuple('MetaLearnerState', ('eta','opt_state'))
Rollout = namedtuple('Rollout',('observation','lifetime_discount','episode_discount','v','action','reward'))

#%%

# initialise RNG
key = random.PRNGKey(1)

# Settings
batch_size = 1 # one state at a time
hidden_size = 64
lstm_size = 64
out_size = 4

# Conv layer:
filters = 16
filter_shape = (3,3)
stride = (1,1)
padding = 'SAME'

# Initialize the network: Conv(16,3,1) -> FC(64) -> FC(policy output)

# Policy network
init_policy, theta_apply = stax.serial(Conv(filters,filter_shape,stride),Relu,Flatten,Dense(hidden_size),Relu,Dense(out_size))
# Conv head:
init_conv, do_conv_head = stax.serial(Conv(filters,filter_shape,stride),Relu,Flatten,Dense(hidden_size),Relu)
# LSTM
init_LSTM, LSTM = stax.serial(LSTM(lstm_size))
# Readout heads:
init_readout, readout = stax.serial(Relu,Dense(1))

# Initialize the parameters and optimizer
lr_theta = 1e-1 # learning rate for policy
lr_lstm  = 1e-3 # learing rate for LSTMs

input_shape = (1,7,7,1)
_, theta    = init_policy(key, input_shape)
_, rew_readin = init_conv(key, input_shape)
_, val_readin = init_conv(key, input_shape)
_, eta_rew  = init_LSTM(key, (1,lstm_size))
_, eta_life = init_LSTM(key, (1,lstm_size))

readout_shape = (1,lstm_size)
_, eta_rew_readout = init_readout(key,readout_shape)
_, eta_val_readout = init_readout(key,readout_shape)

#etas = (eta_rew,eta_rew_readout,eta_life,eta_val_readout,rew_readin,val_readin)
etas = ((rew_readin,eta_rew,eta_rew_readout), (val_readin, eta_life, eta_val_readout))
#core = (normal(key, (1,64,2)),normal(key, (1,64,2)))
core = (np.array(np.stack((np.zeros((1,lstm_size)),np.ones((1,lstm_size))),2)),np.array(0.5*np.ones((1,lstm_size,2))))

#%%
unroll_eta_tp1 = define_unroll_eta_tp1(conv_head=do_conv_head,lstm=LSTM,rew_readout=readout,val_readout=readout)

test = np.array(np.ones((8,7,7,1)))

(reward, value), newcore = unroll_eta_tp1(etas,core,test)

#%%
# Optimizers...
inner_opt_init, inner_opt_update, inner_get_params = optimizers.adam(lr_theta)
inner_opt_state = inner_opt_init(theta)
outer_opt_init, outer_opt_update, outer_get_params = optimizers.adam(lr_lstm)
outer_opt_state = outer_opt_init(etas)

#%% Set named tuples

learnerstate = LearnerState(theta = theta, opt_state=inner_opt_state, core_state = core)
metalearnerstate = MetaLearnerState(eta = etas, opt_state=outer_opt_state)


# %%

episode_discount = 0.9
baseline_cost = 0.01
inner_entropy_cost = 0.01
outer_entropy_cost = 0.01
lifetime_discount = 0.99

#%% IMPORTANT
# 
# #At this point we need to run all code in original.py!

# %%

N_updates = 40
rollout_length = 8
update_freq = 5
rollout_counter = 0

observations = []
rewards = []
actions = []
v = []
episode_discounts = []
lifetime_discounts = []

episode_rewards = []
lifetime_rewards = []

rollouts = []
steps = 0
update = 0

start_learner_state = copy.copy(learnerstate)

while update < N_updates:

    # Restart environment
    state = env.reset()
    state = state
    state = np.expand_dims(np.array(state.astype(np.float32)),-1)
    done = False

    while not done:

        logits = theta_apply(theta,np.expand_dims(state,0))
        key,subkey = random.split(key)
        action = random.categorical(subkey,logits)

        new_state, r, done, _ = env.step(action[0])
        new_state = new_state
        new_state = np.expand_dims(np.array(new_state.astype(np.float32)),-1)
        
        episode_rewards.append(r)

        if r > 0:
            print('Hit the reward!')

        if done:
           lifetime_rewards.append(np.sum(episode_rewards))
           episode_rewards = [] 

        steps += 1

        observations.append(state)
        actions.append(action)
        rewards.append(r)

        state = new_state

        if steps > rollout_length-1:
            this_rollout = Rollout(observation=np.array(observations), 
                                   action = np.array(actions).squeeze(), 
                                   reward = np.array(rewards), 
                                   lifetime_discount = np.array(np.ones((rollout_length))), 
                                   episode_discount = np.array(np.ones((rollout_length))), 
                                   v = np.array(np.ones((rollout_length))))
            rollouts.append(this_rollout)
            rollout_counter += 1
            # Reset rollout lists
            observations = []
            rewards = []
            actions = []
            print('Doing inner update')
            learnerstate = inner_update(learnerstate,metalearnerstate.eta,this_rollout)
            steps = 0

        if rollout_counter > update_freq-1:
            print('\t Running meta learner update. Could take a sec...')
            rollout_counter = 0
            update += 1
            # Weirdly, this occasionally returns a "Tracer" error
            metalearnerstate, grads = outer_update(start_learner_state, metalearnerstate, rollouts)
            rollouts.clear() # clear previous rollouts
            steps = 0
            observations = []
            rewards = []
            actions = []
            # I think we need to do this so that the core state is preserved
            start_learner_state = copy.copy(learnerstate)
            if update_freq >= N_updates:
                break

# %%
