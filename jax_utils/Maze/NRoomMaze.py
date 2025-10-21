#%%
from Maze import Maze
import numpy as np
from utils import Room


#%%

# WORK IN PROGRESS
class NRoomMaze(Maze):

    def __init__(self,size = (9,9),discount = 0.9,nrooms=4,random=False):
        super(NRoomMaze,self).__init__(size=size,discount=discount)
        self.room_list = []

    def maze_setup(self):
        self.main_room = Room(xsize=(0,self.size[0]),ysize=(0,self.size[1]))
        self.main_room.divide(dim = 0,wall_pos=self.size[0]//2,door_pos = self.size[0]//4)
        for r in self.main_room.sub_room_list:
            r.divide(dim=1,wall_pos=r.ysize[1]//2,door_pos=r.xsize[1]//2)
        

