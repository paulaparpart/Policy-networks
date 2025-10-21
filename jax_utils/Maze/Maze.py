# %%
import numpy as np
import itertools
from Maze.utils import rotation_matrix, rotate_around_point
from copy import deepcopy

# Plotting
import matplotlib.pyplot as plt 
from matplotlib.colors import ListedColormap
from matplotlib.colors import BoundaryNorm

# Creates a simple 4 rooms grid maze
class Maze():
    """This is the base class describing a simple maze / gridworld.
    It implements basic functionality, but needs to be extended by children.
    Instantiating just this base class creates a 4 rooms environment with just
    one reward. Children can modify this behaviour by modifying the maze_setup method.
    """

    def __init__(self,size = (11,11),discount = 0.9):
        self.max_steps = 100
        self.steps = 0
        self.done = False # end of game
        self.maze = np.zeros(size)
        self.size = size
        self.lin  = self.maze.flatten(order = 'F')
        self.length = len(self.maze)
        self.center = [self.size[0]//2,self.size[1]//2]
        self.define_actions()
        self.lin  = self.maze.flatten(order = 'F')
        self.discount = discount
        self.objects = {}
        self.maze_setup()
        self.save_instance()

################# Core functions ######################

    def maze_setup(self):
        """The base implementation of the Maze with 4 rooms."""
        self.CreateFourRooms(lims = [self.size[0] // 2,self.size[1] // 2])
        self.P = self.Transitions()
        self.SR = self.ComputeSR(self.P,self.discount)
        self.place_player()
        self.place_rewards(n=1)

    def create_empty(self):
        """Sets up the empty state space"""
        self.maze = np.zeros(self.size)

    def save_instance(self):
        """Makes a copy of the instance to be restored when
        reset() is called."""
        self.default_maze = deepcopy(self.maze)
        self.default_player_pos = deepcopy(self.player_pos)
        self.default_reward_pos = deepcopy(self.positions)

    def reset(self):
        self.maze = deepcopy(self.default_maze)
        self.player_pos = deepcopy(self.default_player_pos)
        self.positions = deepcopy(self.default_reward_pos)
        self.done = False
        self.steps = 0

        return self.render()

    def render(self):
        return self.maze

    # Creates the four rooms problem, where lims are the wall positions
    def CreateFourRooms(self,lims = [4,4]):
        """Builds the classic 4 rooms problem"""
        self.maze = np.zeros(self.size)
        x = lims[0]
        y = lims[1]
        self.maze[:, y] = -1
        self.maze[x,:] = -1
        # Doors:
        door = (lims[0] // 2) + 1
        self.maze[x, y-door] = 0
        self.maze[x, y+door] = 0
        self.maze[x-door, y] = 0
        self.maze[x+door, y] = 0

    def Transitions(self):
        """Sets up the transition matrix P"""
        P = np.zeros((len(self.lin),len(self.lin)))
        for i in range(len(self.lin)):
            count = 0
            for a in self.actions.keys():
                this_state = np.unravel_index(i,self.maze.shape,order = 'F')
                new_state = self.GetSuccessor(this_state,a)
                if new_state == -1:
                    continue
                else:
                    successor = np.ravel_multi_index(new_state,self.maze.shape,order = 'F')
                    P[i,successor] += 1
                    count += 1
            if count > 0:
                P[i,:] /= count  
        return P

    def define_actions(self):
        """Sets the action space.
        Likely need to overwrite by children."""
        self.actions = {"up": [-1, 0],
        "down": [1, 0],
        "right": [0, 1],
        "left": [0, -1]}
    
    def move_rewards(self,move):
        if move[0] == "Translation":
            new_pos = np.copy(self.positions) + move[1]
        elif move[0] == "Rotation":
            new_pos = rotate_around_point(move[1],self.center,np.copy(self.positions))
        elif move[0] == "Random":
            new_pos = np.random.randint(0,self.size[0],size=(len(self.positions),2))
        else:
            return "Invalid motion"
        if self.check_valid(new_pos):
            for i in range(len(self.positions)):
                self.maze[self.positions[i,0],self.positions[i,1]] = 0
                self.maze[new_pos[i,0],new_pos[i,1]] = i+1
                self.objects[i+1] = new_pos[i,:]
            self.positions = new_pos
            self.compute_point_wise_distance()
            return True
        return False

################## LMDP FUNCTIONS ######################

    def ComputeSR(self,policy,discount):
        """Computes the SR using matrix inversion"""
        identity = np.eye(self.maze.size)
        return np.linalg.inv(identity - discount * policy)

    def ComputeLMDP(self,goal):
        """Computes the LMDP given a goal state and 
        returns the controlled dynamics"""
        if not hasattr(self,"P"):
            self.P = self.Transitions()
        Q = np.eye(self.maze.size) * np.exp(-1)
        for i in range(len(self.lin)):
            if self.lin[i] == -1:
                Q[i,i] = 0.00000001
        Q[goal,goal] = 1
        QP = np.matmul(Q,self.P)
        Z = np.ones((len(self.lin),1))
        # Z-Iteration
        for i in range(len(self.lin) + 10):
            Z = np.matmul(QP,Z)
            Z /= np.linalg.norm(Z,2)
        optP = np.copy(self.P)
        for i in range(len(self.lin)):
            if self.lin[i] == -1:
                continue
            optP[i,:] = np.multiply(self.P[i,:],Z.transpose())
            optP[i,:] /= sum(optP[i,:])
        self.Q = Q
        self.Z = Z
        self.optP = optP
        self.QP = QP
        return optP

    def GetOptimalPath(self,start,goal):
        """To be implemented by children.
        Returns the optimal action sequence to the task goal"""
        pass
    
    def compute_dist_to_enter(self):
        """Computes the distance between player and the objects"""
        n_objects = len(self.positions)
        self.dist_to_enter = np.zeros((n_objects,1))
        self.ComputeLMDP(np.ravel_multi_index(self.player_pos,self.maze.shape,order = 'F'))
        for i in range(n_objects):
            pos = [self.positions[i,:],self.player_pos]
            self.dist_to_enter[i] = self.compute_distance(pos)
        return self.dist_to_enter   
    
    # Computes the (inner) distance between all items
    def compute_point_wise_distance(self):
        n = len(self.positions)
        dist = np.zeros((n,n))
        for i in range(n):
            # Compute optimal paths to this state
            self.ComputeLMDP(np.ravel_multi_index(self.positions[i,:],self.maze.shape,order = 'F'))
            for j in range(n):
                if i == j:
                    continue
                pos = [self.positions[j,:],self.positions[i,:]]
                dist[i,j] = self.compute_distance(pos)
                dist[j,i] = dist[i,j]
        self.dist = dist
        return dist

    # Computes the distance between two items given by pos
    def compute_distance(self,pos):
        dist = 0
        start = np.ravel_multi_index(pos[0],self.maze.shape,order = 'F')
        goal  = np.ravel_multi_index(pos[1],self.maze.shape,order = 'F')
        count = 0
        while start != goal:
            if count >= self.maze.size:
                break
            successor = np.where(self.optP[start,:] == np.amax(self.optP[start,:]))
            dist += 1
            start = successor[0][0]
            count += 1
        return dist


     # Rotates (around the origin/centre), translates, or randomly replaces the items 
    
################## Utilities ######################
    def state_policy(self,policy,state):
        """Helper function to reshape a policy vector into grid shape"""
        return np.reshape(policy[state,:],self.maze.shape,order='F')

    def place_player(self,pos=None,value=5):
        """Sets the player position (default is lower left)"""
        if pos is None:
            self.player_pos = [len(self.maze)-1,0] # start at bottom left corner
            self.maze[len(self.maze)-1,0] = value
        else:
            self.player_pos = pos
            self.maze[pos[0],pos[1]] = value
        self.objects["player"] = pos

    def place_items(self,value):
        """Places an item (indicated by a value) at a random position"""
        placed = False
        while not placed:
            pos = np.random.randint(0,self.size[0],size = 2)
            if self.maze[pos[0],pos[1]] == 0:
                self.maze[pos[0],pos[1]] = value
                self.objects[value] = pos
                placed = True
        return pos

    def place_rewards(self,n = 3):
        """Places a number of items at random positions
        and computes distance matrix"""
        # Place rewards
        self.positions = -1*np.ones((n,2))
        for i in range(n):
            self.positions[i,:] = self.place_items(i+1)
        self.positions = self.positions.astype(int)

        # Compute distance matrix
        self.compute_point_wise_distance()
        return self.dist
    
    def GetSuccessor(self,state,action):
        """Helper function to get linear index of successor"""
        state = list(state)
        if self.maze[state[0],state[1]] == -1:
            return -1
        else:
            state[0] += self.actions[action][0]
            state[1] += self.actions[action][1]
            if state[0] >= self.length or state[1] >= self.length:
                return -1
            elif state[0] < 0 or state[1] < 0:
                return -1
            elif self.maze[state[0],state[1]] == -1:
                return -1
            else:
                return state

    def GetLinearIndex(self,state):
        """Return the linear index of the current state 
        using Fortran vectorization"""
        return np.ravel_multi_index(state,self.maze.shape,order = 'F')
    
    def GetLinearSuccessor(self,state,action):
        return self.GetLinearIndex(self.GetSuccessor(state,action))
    
    def GetPlayerPos(self):
        return self.GetLinearIndex(self.player_pos)
    
    # Checks is position is obstacle
    def check_valid(self,new_pos):
        for p in new_pos:
            if self.maze[p[0],p[1]] == -1 or p[0] < 0 or p[0] > self.length:
                return False
            elif p[1] < 0 or p[1] > self.length:
                return False
        return True

    # Checks all possible ciruit lengths
    def check_inner_path_lenghts(self):
        n_vertices = len(self.dist)
        permutations = list(itertools.permutations([i for i in range(n_vertices)]))
        lengths = []
        for i in range(len(permutations)):
            this_perm = permutations[i]
            lengths.append(0)
            for j in range(n_vertices-1):
                lengths[i] += self.dist[this_perm[j],this_perm[j+1]]
        return lengths,permutations

    # Returns full path lengths (inner lengths + distance enter circuit)
    def get_full_path_lengths(self):
        if not hasattr(self,'player_pos'):
            self.place_player()
        inner,perms = self.check_inner_path_lenghts()
        enter = self.compute_dist_to_enter()
        full_length = np.zeros((len(inner),1))
        for i in range(len(inner)):
            full_length[i] += inner[i]
            full_length[i] += enter[perms[i][0]]
        self.full_length = full_length
        return full_length


################## Agent FUNCTIONS ######################
    def move_player(self,action):
        """Represents the game logic"""
        successor = self.GetSuccessor(self.player_pos,action)
        if successor == -1:
            return
        else:
            self.maze[self.player_pos[0],self.player_pos[1]] = 0
            self.maze[successor[0],successor[1]] = 5
            self.player_pos = successor
            self.objects["player"] = successor
    
    def step(self,action):
        """Implements an OpenAI gym type function
        Returns a tuple containing:
        Reward: The reward resulting from this action
        Done: Boolean indicating whether the task has concluded
        Observation: The state or image 
        Info: Additional info (used for debugging)
        """
        self.steps += 1
        key = list(self.actions.keys())[action]
        # check for potential reward:
        successor = self.GetSuccessor(self.player_pos,key)
        if successor == -1:
            return self.return_old()
        
        reward = self.check_rewards(successor)
        done = self.check_end_of_game(successor)
        self.done = done
        observation = self.GetLinearIndex(successor)
        info = self.GetInfo(successor)
        # Finally advance the player
        self.move_player(key)



        return observation, reward, done, info

    def GetInfo(self,successor):
        """Can be implemented by children to provide
        task-dependent information for debugging"""
        return None

    def check_end_of_game(self,successor):
        """Checks if task has been completed / has failed.
        This function needs to be modified by children"""
        if self.maze[successor[0],successor[1]] == 1:
            return True
        elif self.steps >= self.max_steps:
            return True
        else:
            return False

    def return_old(self):
        """Returns the information resulting from an invalid action.
        Simply returns the old state with zero reward """
        return self.GetLinearIndex(self.player_pos),0.,False,None

    def check_rewards(self,state):
        """Checks if new state / transition offers reward.
        This function needs to be modified by children"""
        if self.maze[state[0],state[1]] == 1:
            return 1.
        else:
            return 0.

################## Plotting #############################
    def PlotValueFunction(self):
        """Helper function to plot the value function on the grid"""
        plt.matshow(np.log(np.reshape(self.Z,self.maze.shape,order='F')))

    def plot(self):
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



# %%