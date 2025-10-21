#%% 
from Maze.Maze import Maze
import numpy as np

#%%

class TMaze(Maze):
    def __init__(self,size = (5,5),discount = 0.9,random=False,reward_pos=[0,0],one_hot = False):
        self.max_steps = 100
        self.random_sampling = random
        self.positions = reward_pos
        self.one_hot = one_hot
        super(TMaze,self).__init__(size=size,discount=discount)

    def maze_setup(self):
        self.create_T_maze()
        self.place_player(pos=(self.size[0]-1,self.size[1]//2),value=5)
        if self.random_sampling:
            self.positions = self.place_items(value=1)
        else:
            self.maze[self.positions[0],self.positions[1]] = 1

    def ComputeOptimalValue(self):
        goal = self.GetLinearIndex(self.positions)
        return self.ComputeLMDP(goal)

    def create_T_maze(self):
        self.create_empty()
        self.maze -= 1. # set all to obstacles
        self.maze[:,self.size[1] // 2] = .0
        self.maze[0,:] = .0

    def check_rewards(self,state):
        """Checks if new state / transition offers reward.
        This function needs to be modified by children"""
        if self.maze[state[0],state[1]] > 0.:
            return self.maze[state[0],state[1]]
        else:
            return -.1

    def return_old(self):
        """Returns the information resulting from an invalid action.
        Simply returns the old state with zero reward """
        return self.GetLinearIndex(self.player_pos),-.1,False,None

    # Can uncomment this to also change player location for harder task
    #def reset(self):
    #    super(EmptyRooms,self).reset()
    #    self.maze[self.player_pos[0],self.player_pos[1]] = 0
    #    self.player_pos = self.place_items(value=5)
    #    return self.render()

    def step(self,action):
        obs,rew,done,info = super(TMaze,self).step(action)
        if self.one_hot:
            obs = self.GetLinearIndex(self.player_pos)
        else:
            obs = self.render()
        if rew > 0:
            done = True
        if not done:
            rew = -.1
        return obs, rew, done, info
# %%

class MMaze(TMaze):
    def __init__(self, size = (5,5), discount = 0.9,random=False,reward_pos=[4,0]):
        if reward_pos[0] >= size[0]:
            reward_pos[0] = size[0]-1
        super(MMaze,self).__init__(size=size,discount=discount,random=False,reward_pos=[4,0])

    def create_T_maze(self):
        self.create_empty()
        self.maze -= 1. # set all to obstacles
        self.maze[:,self.size[1] // 2] = .0
        self.maze[0,:] = .0
        self.maze[:,0] = .0
        self.maze[:,-1] = .0
# %%

class BanditTMaze(Maze):
    def __init__(self, size = (3,3), discount = 0.9, random=False, reward_pos_high=[0,0], reward_pos_low=[0,2],one_hot = False):
        self.reward_pos_high = reward_pos_high
        self.reward_pos_low = reward_pos_low
        self.random_sampling = random
        self.positions = []
        self.positions.append(self.reward_pos_high)
        self.positions.append(self.reward_pos_low)
        self.one_hot = one_hot
        super(BanditTMaze,self).__init__(size=size,discount=discount)

    def maze_setup(self):
        self.create_T_maze()
        self.place_player(pos=(self.size[0]//2,self.size[1]//2),value=5)
        if self.random_sampling:
            self.positions = self.place_items(value=1)
        else:
            self.maze[self.positions[0],self.positions[1]] = 1
        self.maze[self.reward_pos_low[0],self.reward_pos_low[1]] = 0.5

    def create_T_maze(self):
        self.create_empty()
        self.maze -= 1. # set all to obstacles
        self.maze[0:self.size[0] // 2,self.size[1] // 2] = .0
        self.maze[0,:] = .0

    def check_rewards(self,state):
        """Checks if new state / transition offers reward.
        This function needs to be modified by children"""
        if self.maze[state[0],state[1]] > 0.:
            return self.maze[state[0],state[1]]
        else:
            return -.1

    def return_old(self):
        """Returns the information resulting from an invalid action.
        Simply returns the old state with zero reward """
        return self.GetLinearIndex(self.player_pos),-.1,False,None

    def step(self,action):
        obs,rew,done,info = super(BanditTMaze,self).step(action)
        if self.one_hot:
            obs = self.GetLinearIndex(self.player_pos)
        else:
            obs = self.render()
        if rew > 0:
            done = True
        if not done:
            rew = -0.1
        return obs, rew, done, info
# %%