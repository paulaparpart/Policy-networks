# %%
import numpy as np
from Maze import Maze

#%%
def save_trials(size = (9,9),n = 10, min_dist = 4):
    for i in range(n):
        X = Maze(size)
        X.place_rewards()
        X.place_player()
        X.compute_dist_to_enter()
        while np.any(X.dist[X.dist > 0] < min_dist) or np.any(X.dist_to_enter < min_dist):
            valid = False
            while not valid:
                valid = X.move_rewards(("Random",None))
            X.compute_dist_to_enter()
        name = 'data/Trial_' + str(i+1) + '.csv'
        np.savetxt(name,X.maze,fmt = '%1.0f',delimiter=',')