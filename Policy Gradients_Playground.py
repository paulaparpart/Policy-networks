
"""
    Policy Gradient Network Tutorial: with REINFORCE Algorithm

    applied to OpenAI's CartPole environment (gym)

"""

import numpy as np
import matplotlib.pyplot as plt
import gym
import sys
import torch
from torch import nn
from torch import optim
print("PyTorch:\t{}".format(torch.__version__))


class policy_estimator():
    def __init__(self, env):
        self.n_inputs = env.observation_space.shape[0]
        self.n_outputs = env.action_space.n

        # Define network
        self.network = nn.Sequential(
            nn.Linear(self.n_inputs, 16),
            nn.ReLU(),
            nn.Linear(16, self.n_outputs),
            nn.Softmax(dim=-1))

    # method called predict that enables us to do a forward pass through the network.
    # Note that calling the predict method requires us to convert our state into a FloatTensor for PyTorch to work with it.
    def predict(self, state):
        action_probs = self.network(torch.FloatTensor(state))
        return action_probs

# are we doing batch training, such that 10 states (batch size 10) are send through the network at once and probabilities given?


env = gym.make('CartPole-v0')
s = env.reset()
pe = policy_estimator(env)
print(pe.predict(s)) # calling the predict function within the class pe?
print(pe.network(torch.FloatTensor(s)))


# I think this is the G function in the pseudo-code
# rewards is a list
# that gets appended in rewards.append(r)  and has up to 10 elements in it I think (for a batch)
# to debug lets use output from total_rewards and cut at 10 elements

# rewards = rewards[1:10]
# gamma=0.99
# # gamma**i is elementwise exponentiation
# for i in range(len(rewards)):
#     gamma**i * rewards[i]

def discount_rewards(rewards, gamma=0.99):
    # discounts them more the further along they are in the vector (are these supposed to be future steps and the first is right now?)
    r = np.array([gamma**i * rewards[i] for i in range(len(rewards))])
    # Reverse the array direction for cumsum and then
    # revert back to the original order
    r = r[::-1].cumsum()[::-1]
    # so this is expected cumulative reward of taking the specific action(reward)?
    return r - r.mean()  # non-standard is subtract the mean of the rewards at the end.

gamma = np.zeros(len(rewards))


# TO DO

# debug what exactly the discount reward function is doing & understand it
# install jax etc. and make deepmind functions compile
# then try to use the google deepmind rlax function instead
# and think about how i can plug them into cartpole environment policy gradient


# REINFORCE ALGORITHM
def reinforce(env, policy_estimator, num_episodes=2000,   batch_size=10, gamma=0.99):
    # Set up lists to hold results
    total_rewards = []
    batch_rewards = []
    batch_actions = []
    batch_states = []
    batch_counter = 1

    # Define optimizer
    optimizer = optim.Adam(policy_estimator.network.parameters(), lr=0.01)

    # get actions space from the cartpole environment
    action_space = np.arange(env.action_space.n)
    ep = 0
    while ep < num_episodes: # episode loop (2000)
        s_0 = env.reset()
        states = []
        rewards = []  # empty list
        actions = []
        done = False
        while done == False:
            # Get actions and convert to numpy array
            # policy_estimator is the class and predict() a method within it
            action_probs = policy_estimator.predict(s_0).detach().numpy()
            action = np.random.choice(action_space, p=action_probs) # now make an action with the action_probs
            # taking a step now in the environment and getting the rewards for the action,
            # step() returns a tuple - array:: screen, float:: reward, bool:: isgameover, debugging info
            s_1, r, done, _ = env.step(action)

            states.append(s_0)
            rewards.append(r)
            actions.append(action)
            s_0 = s_1 # update the current state

            # When a step is done, discount rewards and save everything
            if done:
                # rewards is already a batch vector
                # for each step in the episode, discount rewards
                batch_rewards.extend(discount_rewards(rewards, gamma))
                batch_states.extend(states)
                batch_actions.extend(actions)
                batch_counter += 1   # update the batch count
                # total_rewards is list that gets appended (2000)
                total_rewards.append(sum(rewards))

                # If batch is complete (10 steps?), update network
                if batch_counter == batch_size:  # if batch_counter = 10
                    optimizer.zero_grad() # zero the gradients
                    # convert everything to tensors for the NN
                    state_tensor = torch.FloatTensor(batch_states)
                    # At this point, batch_rewards has 10 elements I think
                    reward_tensor = torch.FloatTensor(batch_rewards)
                    # Actions are used as indices, must be
                    # LongTensor
                    action_tensor = torch.LongTensor(batch_actions)

                    # Calculate loss
                    # for 1 batch (10 episodes)
                    # gets the probabilities via the Neural Network: takes 10 states and gives probabilites
                    # ERROR HERE: reward multiplication should happen before taking log!
                    logprob = torch.log(
                        policy_estimator.predict(state_tensor))
                    # reward_tensor has the discounted rewards from last 10 steps
                    selected_logprobs = reward_tensor * \
                                        logprob[np.arange(len(action_tensor)), action_tensor]
                    # reward is not reduced until here where we take the mean.
                    loss = -selected_logprobs.mean()

                    # action as column,

                    # Calculate gradients
                    loss.backward()
                    # Apply gradients (update the policy)
                    optimizer.step()

                    batch_rewards = []
                    batch_actions = []
                    batch_states = []
                    batch_counter = 1

                avg_rewards = np.mean(total_rewards[-100:])
                # Print running average
                print("\rEp: {} Average of last 100:" +
                      "{:.2f}".format(ep + 1, avg_rewards), end="")
                ep += 1

    return total_rewards



env = gym.make('CartPole-v0')
policy_est = policy_estimator(env)
rewards = reinforce(env, policy_est)

# rewards is a list of length 2000

window = 10
smoothed_rewards = [np.mean(rewards[i-window:i+1]) if i > window
                    else np.mean(rewards[:i+1]) for i in range(len(rewards))]

plt.figure(figsize=(12,8))
plt.plot(rewards)
plt.plot(smoothed_rewards)
plt.ylabel('Total Rewards')
plt.xlabel('Episodes')
plt.show()


# TO DO

# debug what exactly the discount reward function is doing & understand it
# install jax etc. and make deepmind functions compile
# then try to use the google deepmind rlax function instead
# understand what the dm functions are doing

# and think about how i can plug them into cartpole environment policy gradient


