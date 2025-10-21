#%%
import numpy as np
from Maze import Maze

#%%
class KeyBox(Maze):
    """Defines the KeyBox problem from Zheng et al., 2020, Intrinsic rewards"""
    def __init__(self,size = (9,9),discount = 0.9,random=True,reward_pos=None,key=True):
        self.random_sampling = random
        self.reward_pos = reward_pos
        self.key = key
        self.key_pos = None
        self.values = np.empty(3)
        super(KeyBox,self).__init__(size=size,discount=discount)

    def sample_rewards(self):
        self.values[0] = np.random.uniform(-1.,1.) # A
        self.values[1] = np.random.uniform(-.5,0.) # B
        self.values[2] = np.random.uniform(0.,.5) # C

    def maze_setup(self):
        self.create_empty()
        if self.key:
            pos = (np.random.randint(0,self.size[0]),np.random.randint(0,self.size[1]))
        else:
            pos = (2,2)
        self.place_player(pos=pos,value = 5)
        if self.random_sampling:
            self.reward_pos = []
            for i in range(3):
                this_pos = self.place_items(value=i+1)
                self.reward_pos.append(this_pos)
        else:
            for i in range(3):
                this_pos = self.reward_pos[i]
                self.maze[this_pos[0],this_pos[1]] = i+1
        if self.key:
            key_pos = self.place_items(value = 4)
            self.key_pos = key_pos
        
        self.sample_rewards()

    # TO DO: step() function


class RandomABC(KeyBox):
    """Modifies the KeyBox class to give the RandomABC problem from Zheng et al., 2020, Intrinsic rewards"""
    def __init__(self,size = (5,5),discount=0.9,random=False,reward_pos=[[0,0],[4,0],[4,4]],key=False):
        super(RandomABC,self).__init__(size = (5,5),discount=0.9,random=False,reward_pos=[[0,0],[4,0],[4,4]],key=False)
