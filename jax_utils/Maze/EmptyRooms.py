#%% 
from Maze.Maze import Maze
import numpy as np

#%%

class EmptyRooms(Maze):
    def __init__(self,size = (11,11),discount = 0.9,random=True,reward_pos=None):
        self.random_sampling = random
        self.positions = reward_pos
        super(EmptyRooms,self).__init__(size=size,discount=discount)

    def maze_setup(self):
        self.CreateFourRooms(lims = [self.size[0]//2,self.size[1]//2])
        self.place_player(pos=(2,2),value=5)
        if self.random_sampling:
            self.positions = self.place_items(value=1)
        else:
            self.maze[self.positions[0],self.positions[1]] = 1

    def ComputeOptimalValue(self):
        goal = self.GetLinearIndex(self.positions)
        return self.ComputeLMDP(goal)

    # Can uncomment this to also change player location for harder task
    #def reset(self):
    #    super(EmptyRooms,self).reset()
    #    self.maze[self.player_pos[0],self.player_pos[1]] = 0
    #    self.player_pos = self.place_items(value=5)
    #    return self.render()

    def step(self,action):
        obs,rew,done,info = super(EmptyRooms,self).step(action)
        obs = self.render()
        if not done:
            rew = -.1
        return obs, rew, done, info
# %%
