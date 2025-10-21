#%% ORIGINAL PSEUDO CODE FROM ZHENG ET AL, 2020, modified to work with
# my code.

#%% 

# Agent update functions:


"""
Copyright 2020 DeepMind Technologies Limited.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
https://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import jax
from jax import numpy as jnp
import tree # https://github.com/deepmind/tree
from jax import jit

#%%

#from rlax._src.policy_gradients import policy_gradient_loss as policy_gradient_loss_fn
#from utils import policy_gradient_loss_fn
from rlax._src.policy_gradients import entropy_loss as entropy_loss_fn
from rlax._src.multistep import discounted_returns as discounted_return_fn
from jax.experimental.optimizers import clip_grads

@jit
def inner_update(learner_state, eta, rollout):
    """Inner update function.
    Args:
    learner_state: A namedtuple containing theta, opt_state, and core_state.
    theta is the parameters for the policy and the value function;
    opt_state is the optimizer state of the Adam optimizer;
    core_state is the hidden state for the RNN cores
    of the intrinsic reward function and the lifetime value function.
    eta: The parameters for the intrinsic reward function and the lifetime value function.
    rollout: A trajectory with length T + 1, where T is the inner unroll length.
    Returns:
    A new learner_state after one inner-loop update.
    """
    theta = learner_state.theta
    opt_state = learner_state.opt_state
    core_state = learner_state.core_state
    # unroll_eta_tp1 unrolls the the intrinsic reward function and
    # the lifetime value function on the rollout. Here tp1 is short for
    # ‘‘t plus 1’’ because the length of the rollout is T + 1.
    # The implementation of unroll_eta_tp1 is omitted here.
    (r_in, unused_v_lifetime), new_core_state = unroll_eta_tp1(eta, core_state, rollout.observation)
    # discounted_return_fn is a util function that computes the discounted return in RL.
    # The implementation is omitted as it is not the core of our algorithm.
    # A reference implementation can be found at
    # https://github.com/deepmind/rlax/blob/master/rlax/_src/multistep.py
    
    chosen_vals = jnp.take_along_axis(r_in,jnp.expand_dims(rollout.action,1),1).squeeze()
    returns = discounted_return_fn(r_t=chosen_vals,
    discount_t=rollout.episode_discount[1:]*episode_discount,
    v_t=rollout.v[-1])
    advantages = returns - rollout.v[:-1] # need to look into this!
    def inner_loss(theta, rollout, returns, advantages):
        """Inner loss function (surrogate).
        Args:
        theta: The parameters of the policy and the value function.
        rollout: A trajectory with length T + 1, where T is the inner unroll length.
        returns: A tensor with shape [T].
        The return for the last state-action in rollout is dropped.
        advantages: A tensor with shape [T].
        The advantage for the last state-action in rollout is dropped.
        Returns:
        A single scalar, the standard actor-critic loss.
        """
        logits = theta_apply(theta, rollout.observation[:-1])
        masks = rollout.lifetime_discount[:-1]
        # policy_gradient_loss_fn and entropy_loss_fn are util functions that
        # compute the policy gradient loss and entropy regularisation loss.
        # The implementations are omitted as they are not the core of our algorithm.
        # A reference implementation can be found at
        # https://github.com/deepmind/rlax/blob/master/rlax/_src/policy_gradients.py
        pg_loss = policy_gradient_loss_fn(
        logits_t=logits,
        a_t=rollout.action[:-1],
        adv_t=advantages,
        w_t=masks,
        backprop=True)
        entropy_loss = entropy_loss_fn(logits_t=logits, w_t=masks)
        #baseline_loss = 0.5 * jnp.sum(jnp.square(v - returns) * masks)
        return pg_loss + inner_entropy_cost * entropy_loss # + baseline_cost * baseline_loss 
    # jax.grad is a JAX primitive which derives the gradient of a function.
    dl_dtheta = jax.grad(inner_loss)(theta, rollout, returns, advantages)
    #print(dl_dtheta)
    #dl_dtheta = clip_grads(dl_dtheta,2.)
    #print(dl_dtheta)
    # inner_opt_update updates the optimiser statistics.
    #update, new_opt_state = inner_opt_update(0,dl_dtheta, opt_state)
    #new_theta = tree.map_structure(lambda p, u: p + u, theta, update)
    new_opt_state = inner_opt_update(0,dl_dtheta, opt_state)
    new_theta = inner_get_params(new_opt_state)
    new_learner_state = LearnerState(
    theta=new_theta,
    opt_state=new_opt_state,
    core_state=new_core_state)
    return new_learner_state

#%%

#
"""
Copyright 2020 DeepMind Technologies Limited.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
https://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""
import jax
from jax import numpy as jnp
import tree # https://github.com/deepmind/tree
from jax import jit
@jit
def outer_update(learner_state, meta_learner_state, rollouts):
    """Outer update function.
    Args:
    learner_state: A namedtuple containing theta, opt_state, and core_state.
    theta is the parameters for the policy and the value function;
    opt_state is the optimizer state of the Adam optimizer;
    core_state is the hidden state for the RNN cores
    of the intrinsic reward function and the lifetime value function.
    meta_learner_state: A namedtuple containing eta and opt_state.
    eta is the parameters for the intrinsic reward and the lifetime value function;
    opt_state is the optimizer state of the Adam optimizer;
    rollouts: A sequence of N + 1 trajectory, each with length T + 1,
    where N is the outer unroll length and T is the inner unroll length.
    Returns:
    A new meta_learner_state after one outer-loop update.
    """
    def outer_loss(eta, learner_state, rollouts):
        """Outer loss function.
        Args:
        eta: The parameters for the intrinsic reward function and the lifetime value
        function.
        learner_state: A namedtuple containing theta, opt_state, and core_state.
        theta is the parameters for the policy and the value function;
        opt_state is the optimizer state of the Adam optimizer;
        core_state is the hidden state for the RNN cores
        of the intrinsic reward function and the lifetime value function.
        rollouts: A sequence of N + 1 trajectory, each with length T + 1,
        where N is the outer unroll length and T is the inner unroll length.
        Returns:
        A single scalar, the sum of the losses for the intrinsic reward function
        and the lifetime value function.
        """
        # Unroll the inner-loop updates.
        all_r_ex = []
        all_lifetime_discount = []
        all_masks = []
        all_action = []
        all_logits = []
        all_v_lifetime = []
        core_state = learner_state.core_state
        for rollout in rollouts:
            all_r_ex.append(rollout.reward[1:])
            all_lifetime_discount.append(rollout.lifetime_discount[1:])
            all_masks.append(rollout.lifetime_discount[:-1])
            all_action.append(rollout.action[:-1])
            logits = theta_apply(learner_state.theta, rollout.observation[:-1])
            all_logits.append(logits)
            # unroll_eta_tp1 unrolls the the intrinsic reward function and
            # the lifetime value function on the rollout. Here tp1 is short for# ‘‘t plus 1’’ because the length of the rollout is T + 1.
            # The implementation of unroll_eta_tp1 is omitted here.
            (unused_r_in, v_lifetime), core_state = unroll_eta_tp1(eta, core_state, rollout.observation)
            all_v_lifetime.append(v_lifetime[:-1])
            bootstrap_value_v_lifetime = v_lifetime[-1]
            learner_state = inner_update(learner_state, eta, rollout)
        # Compute lifetime return and advantage.
        #
        # discounted_return_fn is a util function that computes the discounted return in RL.
        # The implementation is omitted as it is not the core of our algorithm.
        # A reference implementation can be found at
        # https://github.com/deepmind/rlax/blob/master/rlax/_src/multistep.py
        all_r_ex = jnp.concatenate(all_r_ex)
        all_lifetime_discount = jnp.concatenate(all_lifetime_discount)
        lifetime_return = discounted_return_fn(
        r_t=all_r_ex,
        discount_t=all_lifetime_discount*lifetime_discount,
        v_t=bootstrap_value_v_lifetime)
        all_v_lifetime = jnp.concatenate(all_v_lifetime).squeeze()
        #print('return: ' + str(lifetime_return.shape))
        #print('lifetimev: ' + str(all_v_lifetime.shape) )
        lifetime_advantage = lifetime_return - all_v_lifetime
        # Outer-loop policy gradient loss.
        # Note that the updated policy is evaluated by the *next* rollout.
        #
        # policy_gradient_loss_fn and entropy_loss_fn are util functions that
        # compute the policy gradient loss and entropy regularisation loss.
        # The implementations are omitted as they are not the core of our algorithm.
        # A reference implementation can be found at
        # https://github.com/deepmind/rlax/blob/master/rlax/_src/policy_gradients.py
        valid_logits = jnp.concatenate(all_logits[1:])
        #print(valid_logits)
        valid_action = jnp.concatenate(all_action[1:])
        #print(valid_action)
        pg_mask = jnp.concatenate(all_masks[1:])
        #print(pg_mask)
        valid_lifetime_advantage = lifetime_advantage[-len(valid_logits):].squeeze()
        #print('Size is: ' + str(valid_lifetime_advantage.shape))
        #print(valid_lifetime_advantage)
        pg_loss = policy_gradient_loss_fn(
        logits_t=valid_logits,
        a_t=valid_action,
        adv_t=valid_lifetime_advantage,
        w_t=pg_mask,
        backprop=False)
        entropy_loss = entropy_loss_fn(logits_t=valid_logits, w_t=pg_mask)
        # Lifetime value function regression loss.
        # Note that we do NOT update the lifetime value function on the last rollout,
        # which is for computing the meta-gradient only.
        valid_v_lifetime = all_v_lifetime[-len(valid_logits):]
        valid_lifetime_return = lifetime_return[:len(valid_logits)]
        baseline_mask = jnp.concatenate(all_masks[:-1])
        baseline_loss = 0.5 * jnp.sum(
        jnp.square(valid_v_lifetime - valid_lifetime_return) * baseline_mask)
        #print('PG loss: ' + str(pg_loss))
        return pg_loss + baseline_cost * baseline_loss# + outer_entropy_cost * entropy_loss
    # jax.grad is a JAX primitive which derives the gradient of a function.
    eta = meta_learner_state.eta
    dm_deta = jax.grad(outer_loss)(eta, learner_state, rollouts)
    # outer_opt_update updates the optimiser statistics.
    opt_state = meta_learner_state.opt_state
    new_opt_state = outer_opt_update(0,dm_deta, opt_state)
    #new_eta = tree.map_structure(lambda p, u: p + u, eta, update)
    new_eta = outer_get_params(new_opt_state)
    new_meta_learner_state = MetaLearnerState(
    eta=new_eta,opt_state=new_opt_state,
    )
    return new_meta_learner_state, dm_deta
# %%
