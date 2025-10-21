#%% 
from Maze import Maze
import numpy as np

#%%

class TMaze(Maze):
    def __init__(self,size = (5,5),discount = 0.9,random=False,reward_pos=[0,0]):
        self.random_sampling = random
        self.positions = reward_pos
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



    # Can uncomment this to also change player location for harder task
    #def reset(self):
    #    super(EmptyRooms,self).reset()
    #    self.maze[self.player_pos[0],self.player_pos[1]] = 0
    #    self.player_pos = self.place_items(value=5)
    #    return self.render()

    def step(self,action):
        obs,rew,done,info = super(TMaze,self).step(action)
        obs = self.render()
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
