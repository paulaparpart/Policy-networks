#%%

import jax.numpy as np
from jax import grad, jit, vmap, value_and_grad
from activation_funs import *

#%%
def update_fun(loss_fun,opt_update,get_params):
    @jit
    def update(params,x,y,opt_state):
        """Forward pass and gradient update"""
        loss, grads = value_and_grad(loss_fun)(params,x,y)
        opt_state = opt_update(0,grads, opt_state)
        return get_params(opt_state), opt_state, loss

    return update

@jit
def epsilon_greedy(logits,epsilon):
    probs = softmax(logits)
    out = epsilon / 2 + (1-epsilon) * probs
    return out


#%%

# %% UTILITIES FOR THE INTRINSIC REWARD IMPLEMENTATION

from jax.nn.functions import sigmoid
from jax.numpy import arctan

def define_unroll_eta_tp1(conv_head,lstm,rew_readout,val_readout):

    def unroll_eta_tp1(eta,core_state,rollout):
        ((in_r,r,out_r),(in_v,v,out_v)) = eta

        # Unroll intrinsic
        inputs = (core_state[0],conv_head(in_r,rollout))
        rnn_output = lstm(r,inputs)
        new_core1 = rnn_output[-1,:,:,:]
        intrinsic_reward = arctan(rew_readout(out_r,rnn_output[:,:,:,0]).squeeze())

        # Unroll lifetime value
        inputs = (core_state[1],conv_head(in_v,rollout))
        rnn_output_v = lstm(v,inputs)
        new_core2 = rnn_output_v[-1,:,:,:]
        lifetime_value = val_readout(out_v,rnn_output_v[:,:,:,0]).squeeze()

        # Re-stack core:
        new_core_state = (new_core1, new_core2)

        return ((intrinsic_reward,lifetime_value),new_core_state)

    return unroll_eta_tp1

# %%
from rlax._src.policy_gradients import policy_gradient_loss
from rlax._src import distributions
from jax.lax import stop_gradient
import jax.numpy as jnp
import jax

def policy_gradient_loss_fn(logits_t,a_t,adv_t,w_t,backprop = True):

    log_pi_a_t = distributions.softmax().logprob(a_t, logits_t)
    #adv_t = jax.lax.stop_gradient(adv_t)
    if not backprop:
        adv_t = jax.lax.stop_gradient(adv_t)
        #log_pi_a_t = jax.lax.stop_gradient(log_pi_a_t)
    loss_per_timestep = -log_pi_a_t * adv_t
    return jnp.mean(loss_per_timestep * w_t)

# %%
