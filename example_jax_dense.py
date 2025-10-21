# LRSPACE PROJECT - WORMS PROOF-OF-CONCEPT
# Xavier Roberts-Gaal, Saxe/Summerfield Lab, 17 July 2020
"""Proof-of-concept of worms dataset using JAX and deep linear network,
training on only one exemplar per worm class"""
##
# Imports
import matplotlib.pyplot as plt
import numpy as onp
# import sklearn

import jax.numpy as np
from jax import grad, jit, vmap, random
from jax import nn  # normalization
from jax.experimental import stax, optimizers
# from sklearn.manifold import MDS

# from utils import data_utils
# from utils.plotting import calculate_hidden_covariances
from lrspace01.utils import data_utils
from lrspace01.utils.plotting_yc import calculate_hidden_covariances

# import learningrules
print("imported ok")

# %% codecell

# Loading data
DATA_DIR = "lrspace01/worms_data_cropped"  # Directory for training data
DIMS = (101, 101)  # Dimensions of input images
data = data_utils.load_worms_data_semantics(DATA_DIR, DIMS)
print("loaded")

# Flatten input data so the dense network can train
data = (np.array([np.array(np.ravel(i)) for i in data[0]]), data[1])

# remove mean and norm by std
do_Zscore = True
if do_Zscore:
    data2 = (nn.normalize(data[0]), data[1])
else:
    data2 = data

# q, r = np.linalg.qr(data[0], mode='complete')
# print(np.shape(q))
# cc = onp.cov(q)
# plt.imshow(cc, cmap='Reds')
# data2 = (q, data[1])

# There are 20 images per class, so take every 20 to get one exemplar
train = (data[0][::20], data[1][::20])
#train = (data2[0], data2[1])
x = train[0]
y = train[1]
print(y)
print(onp.shape(y))
print(onp.shape(x))
##
#plt.hist(y, bins='auto')

# cc = onp.cov(y)
# plt.imshow(cc, cmap='Reds')

# fig, ax = plt.subplots()
# cax = fig.add_axes([0.27, 0.8, 0.5, 0.05])
# im = ax.imshow(cc, cmap='gist_earth')
# fig.colorbar(im, cax=cax, orientation='horizontal')
# plt.show()
#
# Handle randomness
KEY = random.PRNGKey(1)


# Initialize network without using stax api
def random_params(m, n, key, scale=1e-10):
    w_key, b_key = random.split(key)
    return scale * random.normal(w_key, (n, m)), scale * random.normal(b_key, (n,))


def init(sizes, key):
    keys = random.split(key, len(sizes))
    return [random_params(m, n, k) for m, n, k in zip(sizes[:-1], sizes[1:], keys)]


def predict(params, image):
    activations = image
    for w, b in params:
        activations = np.maximum(0, (np.dot(w, activations) + b))
    return activations


def loss(params, images, targets):
    return 0.5 * np.mean((batched_predict(params, images) - targets) ** 2)


batched_predict = vmap(predict, in_axes=(None, 0), out_axes=0)
grad_loss = lambda state, x, y: grad(loss)(get_params(state), x, y)

print("ok")
#
# %% codecell

# Training loop

STEP_SIZE = 0.01
LAYER_SIZES = [10201, 30, 15]

# Initialize the network and optimizer
params = init(LAYER_SIZES, KEY)

opt_init, opt_update, get_params = optimizers.sgd(STEP_SIZE)

# Jit things to make training go faster!
loss = jit(loss)
grad_loss = jit(grad_loss)
opt_update = jit(opt_update)

#
# Initialize the training loop
opt_state = opt_init(params)
train_losses = []
opt_states = []

max_ep = 50000
# Run the training loop
for i in range(max_ep):
    opt_state = opt_update(i, grad_loss(opt_state, *train), opt_state)
    opt_states += [opt_state]
    train_losses += [loss(get_params(opt_state), *train)]
    if i % 100 == 0:
        print("Epoch {} Completed".format(i))

plt.plot(train_losses)
plt.show()
##
# %% codecell
# Plotting
step = 10000
covs1, covs2, covs3, covs4 = calculate_hidden_covariances(train, get_params, opt_states, max_ep, step)
number_panel = int(np.rint(max_ep / step))
print(number_panel)

fig, axes = plt.subplots(1, number_panel)
# fig.suptitle('Hidden activity RSMs for 3-layer NONLINEAR dense network\n trained with SGD on worms semantic learning task\n with 1 exemplar per worm')
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])
for i in range(len(axes)):
    axes[i].set_xlabel('t = {}'.format(step * i))
    axes[i].imshow(covs4[i], cmap = 'viridis')
# fig.savefig('worms_semantics_dense_one_exemplar_relu_RSMs')