#%%

from Maze import Maze
import numpy as np

#%%
class CorridorMaze(Maze):

    """Creates a maze of corridors using the BackTracker algorithm.
    Inherits from the Maze class.
    """

    def __init__(self,size = (11,11),discount = 0.9):
        super(CorridorMaze,self).__init__(size=size,discount=discount)

    def maze_setup(self):
        self.Set_Obstacles()
        self.Set_Visits()
        self.Set_VisitDict()
        self.BackTracker()

    def Set_Visits(self):
        self.visits = self.maze.copy()
        for i in range(self.size[0]):
            for j in range(self.size[1]):
                if i % 2 == 0 and j % 2 == 0:
                    self.visits[i,j] = 0
    

    def Set_VisitDict(self):
        self.connections = {0: [-2,0],
        1: [2,0],
        2: [0,2],
        3: [0,-2]}
      
    def Set_Obstacles(self):
        for i in range(self.size[0]):
            if i % 2 == 1:
                self.maze[i,:] = -1
                self.maze[:,i] = -1

    def BackTracker(self,x=0,y=0):
        self.visits[x,y] = 1

        for i in np.random.permutation([0,1,2,3]):
            new_state = self.GetNeighbor([x,y],i)
            if new_state == -1:
                continue
            if self.visits[new_state[0],new_state[1]] == 1:
                continue
            self.maze[x + (self.connections[i][0])//2,y + (self.connections[i][1])//2] = 0
            self.BackTracker(new_state[0],new_state[1])


    def GetNeighbor(self,state,action):
        new_state = state.copy()
        new_state[0] = state[0] + self.connections[action][0]
        new_state[1] = state[1] + self.connections[action][1]

        if new_state[0] < 0 or new_state[1] < 0:
            return -1
        elif new_state[0] >= self.size[0] or new_state[1] >= self.size[1]:
            return -1
        else:
            return new_state

# %%
