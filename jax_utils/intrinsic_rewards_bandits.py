#%%
# HOUSEKEEPING

import os
# keep the names small and concise
path = "/Users/paulaparpart/PycharmProjects/TF_Test/Policy-networks/jax_utils"
os.chdir(path)
os.getcwd()
sys.path.append(".")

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
from networks import LSTM as LSTM_init
from loss_funs import policy_gradient_loss_external, policy_and_entropy_loss

# General
import time
import matplotlib.pyplot as plt
import numpy as onp
from collections import namedtuple
import copy

# Bandit "Maze"
from Maze.TMaze import BanditTMaze
from Maze.TMaze import TMaze

# Plotting
import matplotlib.pyplot as plt

# Check if 32 bit precision was the issue:
from jax.config import config
#config.update("jax_enable_x64", True)
config.update("jax_debug_nans", True)

#%%

# every 20 trials, it moves around with Tmaze()
env = TMaze(size=(5,5))
#env = BanditTMaze(size = (5,5),reward_pos_low=[0,4])
env.plot()

#%% Define named tuples

LearnerState = namedtuple('LearnerState', ('theta','opt_state','core_state'))
MetaLearnerState = namedtuple('MetaLearnerState', ('eta','opt_state'))
Rollout = namedtuple('Rollout',('observation','lifetime_discount','episode_discount','v','action','reward'))

#%%

# initialise RNG
key = random.PRNGKey(134)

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
init_LSTM, LSTM = stax.serial(LSTM_init(lstm_size))
# Readout heads:
init_readout_rew, readout_rew = stax.serial(Relu,Dense(4))
init_readout_val, readout_val = stax.serial(Relu,Dense(1))

# Initialize the parameters and optimizer
lr_theta = 1e-3 # learning rate for policy
lr_lstm  = 1e-3 # learing rate for LSTMs

input_shape = (1,5,5,1)
_, theta    = init_policy(key, input_shape)
key,subkey = random.split(key)
_, rew_readin = init_conv(key, input_shape)
key,subkey = random.split(key)
_, val_readin = init_conv(key, input_shape)
key,subkey = random.split(key)
_, eta_rew  = init_LSTM(key, (1,lstm_size))
key,subkey = random.split(key)
_, eta_life = init_LSTM(key, (1,lstm_size))

readout_shape = (1,lstm_size)
key,subkey = random.split(key)
_, eta_rew_readout = init_readout_rew(key,readout_shape)
key,subkey = random.split(key)
_, eta_val_readout = init_readout_val(key,readout_shape)

# Stack etas
etas = ((rew_readin,eta_rew,eta_rew_readout), (val_readin, eta_life, eta_val_readout))
std = 1.
key,subkey = random.split(key)
normal_init = normal(std)
#core = (normal_init(key, (1,64,2)),normal_init(key, (1,64,2))) # normal init if required
core = (np.array(np.zeros((1,lstm_size,2))),np.array(np.zeros((1,lstm_size,2))))


#%%
unroll_eta_tp1 = define_unroll_eta_tp1(conv_head=do_conv_head,lstm=LSTM,rew_readout=readout_rew,val_readout=readout_val)

test = np.array(np.ones((8,5,5,1)))

(reward, value), newcore = unroll_eta_tp1(etas,core,test)

#%%
# Optimizers...
inner_opt_init, inner_opt_update, inner_get_params = optimizers.sgd(lr_theta)
inner_opt_state = inner_opt_init(theta)
outer_opt_init, outer_opt_update, outer_get_params = optimizers.adam(lr_lstm)
outer_opt_state = outer_opt_init(etas)

#%% Set named tuples

learnerstate = LearnerState(theta = theta, opt_state=inner_opt_state, core_state = core)
metalearnerstate = MetaLearnerState(eta = etas, opt_state=outer_opt_state)


# %%

Settings = namedtuple('Settings',('episode_discount','baseline_cost','inner_entropy_cost',
'outer_entropy_cost','lifetime_discount','only_extrinsic'))


episode_discount = 0.9
baseline_cost = 1.0
inner_entropy_cost = 0.01
outer_entropy_cost = 0.01
lifetime_discount = 0.99
only_extrinsic = False

settings = Settings(episode_discount,baseline_cost,inner_entropy_cost,outer_entropy_cost,lifetime_discount,only_extrinsic)

from update_algos import *

inner_update = define_inner_update(unroll_eta_tp1,theta_apply,inner_opt_update,inner_get_params,settings)
outer_update = define_outer_update(unroll_eta_tp1,theta_apply,inner_update,outer_opt_update,outer_get_params,settings)
#%%

# define useful states:
x = env.reset()
x = np.expand_dims(np.array(x.astype(np.float32)),-1)
y,_,_,_ = env.step(0)
y,_,_,_ = env.step(0)
y,_,_,_ = env.step(0)
y,_,_,_ = env.step(0)
env.plot()
y = np.expand_dims(np.array(y.astype(np.float32)),-1)
states = np.stack([x,y])

@jit
def check_intrinsic_reward(etas,core,states):
    (r,_), _ = unroll_eta_tp1(etas,core,states)
    start = r[0,0] - np.max(r[0,:]) # move up into port
    port = r[1,3] - np.max(r[1,:]) # choose left at port
    return start, port

start,port = check_intrinsic_reward(etas,core,states)

#from original import inner_update, outer_update
# %%

N_updates = 5000
rollout_length = 8
update_freq = 5
rollout_counter = 0

observations = []
rewards = []
actions = []
v = []
episode_discounts = []
lifetime_discounts = []

agent_rewards = []
agent_steps = []
episode_rewards = []
lifetime_rewards = []

i_start = []
i_start.append(start)
i_port = []
i_port.append(port)

rollouts = []
steps = 0 
update = 0
agent_episodes = 0

start_learner_state = copy.copy(learnerstate)
episode_steps = []
current_agent_steps = []

#for e in range(N_updates):
while update < N_updates:

    # Restart environment
    state = env.reset()
    state = np.expand_dims(np.array(state.astype(np.float32)),-1)
    done = False

    if agent_episodes%200 == 0 and agent_episodes > 0:
        #key = random.PRNGKey(129)
        key,subkey = random.split(key)
        _, theta    = init_policy(key, input_shape)
        inner_opt_init, inner_opt_update, inner_get_params = optimizers.sgd(lr_theta)
        inner_opt_state = inner_opt_init(theta)
        learnerstate = LearnerState(theta = theta, opt_state=inner_opt_state, core_state = core)
        start_learner_state = copy.copy(learnerstate)
        current_agent_steps = []
        #print("Started new agent.")

    while not done:

        logits = theta_apply(learnerstate.theta,np.expand_dims(state,0))
        key,subkey = random.split(key)
        action = random.categorical(subkey,logits)

        new_state, r, done, _ = env.step(action[0])

        new_state = np.expand_dims(np.array(new_state.astype(np.float32)),-1)
        
        episode_rewards.append(r)

        if env.steps >= 100:
            done = True

        if done:
            agent_episodes += 1
            episode_steps.append(env.steps)
            agent_rewards.append(r)
            agent_steps.append(episode_steps[-1])
            lifetime_rewards.append(np.sum(episode_rewards))
            current_agent_steps.append(env.steps)
            #lifetime_rewards.append(r)
            episode_rewards = [] 
            # save intrinsic rewards:
            start,port = check_intrinsic_reward(metalearnerstate.eta,learnerstate.core_state,states)
            i_start.append(start)
            i_port.append(port)
            if agent_episodes%200 == 0:
                #print("Steps taken: " + str(episode_steps[-1]))
                print("TMaze_Key134_Steps taken last 50 episodes: " + str(np.mean(np.array(current_agent_steps[-50:]))))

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
                                   v = np.array(np.zeros((rollout_length))))
            rollouts.append(this_rollout)
            rollout_counter += 1
            # Reset rollout lists
            observations = []
            rewards = []
            actions = []
            #print('Doing inner update')
            learnerstate = inner_update(learnerstate,metalearnerstate.eta,this_rollout)
            steps = 0

        if rollout_counter > update_freq-1:
            rollout_counter = 0
            update += 1
            if update%10000 == 0:
                print('Update no: ' + str(update))
                #print('Readout grads:' + str(grads[0][2]))
            # Weirdly, this occasionally returns a "Tracer" error
            metalearnerstate, grads = outer_update(start_learner_state, metalearnerstate, rollouts)

            # I think we need to do this so that the core state is preserved
            start_learner_state = copy.copy(learnerstate)

            if update %5000 == 1:
                list_params = list(metalearnerstate.eta)
                #np.savez('iTMaze_key133_conv_adam_lrtheta_{:1.3f}_lreta_{:1.3f}.npz'.format(lr_theta,lr_lstm),name1=agent_episodes,name2=agent_rewards,name3=agent_steps,name4=list_params,name5=core,name6=lifetime_rewards,name7=i_port,name8=i_start)

            if update >= N_updates:
                break
            rollouts.clear() # clear previous rollouts
            steps = 0
            observations = []
            rewards = []
            actions = []

# %%

#plt.scatter(range(len(lifetime_rewards)),lifetime_rewards)

# Plot all rewards (at end of episode)
N = 50
run_mean = np.convolve(np.array(lifetime_rewards),np.ones((N,))/N,mode='valid')
plt.plot(range(len(run_mean)),run_mean)
plt.show()
# %%

# Plot the estimated relative values for start and port states
plt.plot(range(len(i_start)),i_start)
plt.plot(range(len(i_port)),i_port)
plt.show()

# %%

n_episodes = agent_episodes // 200
n_steps = n_episodes * 200

# Average performance per time step (across bandits)
x = np.reshape(np.array(agent_steps[:n_steps]),(n_episodes,200))
plt.plot(range(200),x[:50,:].mean(0),color = (0.5,0.5,0.5))
plt.plot(range(200),x[-50:,:].mean(0),color = (0,0,0))
plt.xlabel('Agent episode')
plt.ylabel('Steps to goal - 6 is optimal')
plt.title('First 50 agents (grey) versus last 50 (black')

#%%
# Average per bandit
plt.plot(range(n_episodes),x.mean(1))
# %%
# Smoothed version of the above
N = 10
means = x.mean(1)
run_mean = np.convolve(np.array(means),np.ones((N,))/N,mode='valid')
plt.plot(range(len(run_mean)),run_mean)
plt.xlabel('Agent number')
plt.ylabel('Steps to goal - lifetime average')
plt.show()
# %%
start_vals = np.reshape(np.array(i_start[:n_steps]),(n_episodes,200)) 
port_vals  = np.reshape(np.array(i_port[:n_steps]),(n_episodes,200)) 
plt.plot(range(200),start_vals.mean(0))
plt.plot(range(200),port_vals.mean(0))
plt.xlabel('Agent episode')
plt.ylabel('Difference to best')
# %%
plt.plot(range(100),start_vals[:100,:].mean(1))
plt.plot(range(100),port_vals[:100,:].mean(1))
plt.xlabel('Agent number')
plt.ylabel('Difference to best')

# %% Plotting a policy (needs a few better fixes...)

def plot_policy(self,policy):
        """Plots the policy-derived action for each state"""
        cmap = np.asarray([[0.,0.,0.,1.], # Obstacle
                [.7,.7,.7,1.], #Floor
                [1.,0.,0.,1.], # A
                [1.,1.,0.,1.], # B
                [0.,.7,0.,1.], # C
                [.1,.1,.1,1.], # Key
                [0.,0.,1.,1.]]) # Player
        cmap = ListedColormap(cmap)
        norm = BoundaryNorm([-2,-.9,0.1,1.1,2.1,3.1,4.1,5.1],cmap.N)
        plt.pcolor(self.maze,cmap=cmap,norm = norm,edgecolors='k',linewidths=2.)
        plt.gca().invert_yaxis()
        for row in range(self.size[0]):
            for col in range(self.size[1]):
                if policy[row,col] in [0,1,2,3]:
                    action = self.actions[list(self.actions.keys())[int(policy[row,col])]]
                    plt.quiver(col+.5,row+.5,0.75*action[1],-0.75*action[0])
        plt.show()

env.plot_policy = plot_policy
# %%
# define useful states:
states = []
x = env.reset()
x = np.expand_dims(np.array(x.astype(np.float32)),-1)
states.append(x)
y,_,_,_ = env.step(0)
y = np.expand_dims(np.array(y.astype(np.float32)),-1)
states.append(y)
y,_,_,_ = env.step(0)
y = np.expand_dims(np.array(y.astype(np.float32)),-1)
states.append(y)
y,_,_,_ = env.step(0)
y = np.expand_dims(np.array(y.astype(np.float32)),-1)
states.append(y)
y,_,_,_ = env.step(0)
env.plot()
y = np.expand_dims(np.array(y.astype(np.float32)),-1)
states.append(y)
y,_,_,_ = env.step(3)
y = np.expand_dims(np.array(y.astype(np.float32)),-1)
states.append(y)
y,_,_,_ = env.step(3)
y = np.expand_dims(np.array(y.astype(np.float32)),-1)
#states.append(y)
#states = np.stack([x,y])
states = np.array(states)
# %%
(r,v),_ = unroll_eta_tp1(metalearnerstate.eta,core,states)

policy = onp.ones((5,5)) * -1
best = np.argmax(r,axis=1)
policy[4,2] = best[0]
policy[3,2] = best[1] 
policy[2,2] = best[2]
policy[1,2] = best[3] 
policy[0,2] = best[4] 
policy[0,1] = best[5] 
policy[0,4] = 3
policy[0,3] = 3

env.plot_policy(env,policy)
# %%
