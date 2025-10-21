#%%

import jax.numpy as np
from jax import grad, jit, vmap, lax
from activation_funs import softmax
from rlax._src.policy_gradients import policy_gradient_loss as rlax_loss
from rlax._src.policy_gradients import entropy_loss
#%%


def mse_loss(net):
    """"Defines the MSE loss function to operate on the specified net
    Includes the forward pass"""
    def loss_fun(params,inputs,targets):
        predictions = net(params,inputs)
        return np.mean((predictions-targets)**2)
    return loss_fun

@jit
def policy_gradient_loss(net):
    """Defines the policy gradient loss"""
    def loss_fun(params,inputs,actions,values):
        """Takes the observations, executed actions, and montecarlo returns
        Assumes that net outputes logits (unnormalized action preferences)"""
        log_pi = np.log(softmax(net(params,inputs)))
        # Take actions that were uses
        log_pi_a = np.take_along_axis(log_pi,np.expand_dims(actions,1),1)
        values = lax.stop_gradient(values)
        loss_stepwise = -np.multiply(log_pi_a,values)
        return -np.mean(loss_stepwise)

    return loss_fun

@jit
def policy_gradient_loss_external(net):
    """"""
    def loss_fun(params,inputs,actions,values):
        logits = net(params,inputs)
        weights = np.array(np.ones(values.shape,dtype=np.float32))
        return rlax_loss(logits,actions,values,weights)

    return loss_fun

def policy_and_entropy_loss(net):
    """"""
    def loss_fun(params,inputs,actions,values):
        logits = net(params,inputs)
        weights = np.array(np.ones(values.shape,dtype=np.float32))
        entropy = entropy_loss(logits,weights)
        return (rlax_loss(logits,actions,values,weights) + 0.01 * entropy)
    
    return loss_fun

# %%
from rlax._src.policy_gradients import policy_gradient_loss
from rlax._src import distributions
from jax.lax import stop_gradient
import jax.numpy as jnp
import jax

def policy_gradient_loss_fn(logits_t,a_t,adv_t,w_t,backprop = True):

    log_pi_a_t = distributions.softmax().logprob(a_t, logits_t)
    if not backprop:
        adv_t = jax.lax.stop_gradient(adv_t)
    #log_pi_a_t = jax.lax.stop_gradient(log_pi_a_t)
    loss_per_timestep = -log_pi_a_t * adv_t
    return jnp.mean(loss_per_timestep * w_t)