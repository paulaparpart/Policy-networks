# %%
import numpy as np

#%%
# Helper function for rotation matrix
def rotation_matrix(degrees):
    theta = np.radians(degrees)
    c, s = np.cos(theta), np.sin(theta)
    return np.array(((c, -s), (s, c)))


def rotate_around_point(degrees,point,vectors):
    matrix = rotation_matrix(degrees)
    for i in range(len(vectors)):
        vectors[i,0] -= point[0]
        vectors[i,1] -= point[1]
        vectors[i,:] = np.matmul(matrix,vectors[i,:]).round().astype(int)
    vectors += point
    return vectors

#%%
class Room():

    def __init__(self,xsize=(0,8),ysize=(0,8),door=None):

        self.xsize = xsize
        self.ysize = ysize
        self.door  = door

        self.sub_room_list = []

    def divide(self,dim=np.random.randint(0,2),wall_pos=None,door_pos=None):
        
        if self.xsize[1] - self.xsize[0] < 4 or self.ysize[1] - self.ysize[0] < 4:
            return None

        if dim == 0:
            dims = self.xsize
        else:
            dims = self.ysize
        
        if wall_pos is None:
            wall_pos = np.random.randint(dims[0]+2,dims[1]-1)

        if dim == 0:
            if door_pos is None:
                door_pos = [wall_pos,np.random.randint(self.ysize[0]+1,self.ysize[1])]
            room1 = Room(xsize=(dims[0],wall_pos),ysize=self.ysize,door = door_pos)
            room2 = Room(xsize=(wall_pos,dims[1]),ysize=self.ysize,door = door_pos)
        else:
            if door_pos is None:
                door_pos = [np.random.randint(self.xsize[0]+1,self.xsize[1]),wall_pos]
            room1 = Room(xsize=self.xsize,ysize=(dims[0],wall_pos),door= door_pos)
            room2 = Room(xsize=self.xsize,ysize=(wall_pos,dims[1]),door = door_pos)

        self.sub_room_list.append(room1)
        self.sub_room_list.append(room2)

    # Print function
    def __str__(self):
        text = ["Room of size x: " + str(self.xsize[0]) + ", " + str(self.xsize[1]), 
                " and y: " + str(self.ysize[0]) + ", " + str(self.ysize[1]),
                " with door at: " + str(self.door)]
        return ', '.join(text)