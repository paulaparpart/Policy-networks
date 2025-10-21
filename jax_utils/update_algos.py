#%% ORIGINAL PSEUDO CODE FROM ZHENG ET AL, 2020, modified to work with
# my code.

#%% 

# Agent update functions:

import jax
from jax import numpy as jnp
import tree # https://github.com/deepmind/tree
from jax import jit
from rlax._src.policy_gradients import entropy_loss as entropy_loss_fn
from rlax._src.multistep import discounted_returns as discounted_return_fn
from jax.experimental.optimizers import clip_grads
from loss_funs import policy_gradient_loss_fn

from collections import namedtuple

#%% Define tuples

LearnerState = namedtuple('LearnerState', ('theta','opt_state','core_state'))
MetaLearnerState = namedtuple('MetaLearnerState', ('eta','opt_state'))
Rollout = namedtuple('Rollout',('observation','lifetime_discount','episode_discount','v','action','reward'))


#%% Define functions
def define_inner_update(unroll_fun,policy_net,inner_opt_update,inner_get_params,settings):

    unroll_eta_tp1 = unroll_fun
    theta_apply = policy_net
    inner_entropy_cost = settings.inner_entropy_cost
    episode_discount = settings.episode_discount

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

        (r_in, unused_v_lifetime), new_core_state = unroll_eta_tp1(eta, core_state, rollout.observation)

        if settings.only_extrinsic:
            chosen_vals = rollout.reward[:-1]
        else:
            chosen_vals = jnp.take_along_axis(r_in,jnp.expand_dims(rollout.action,1),1).squeeze()
            chosen_vals = chosen_vals[:-1]
        returns = discounted_return_fn(r_t=chosen_vals,
        discount_t=rollout.episode_discount[:-1]*episode_discount,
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

    return inner_update
#%%

def define_outer_update(unroll_fun,policy_net,inner_update,outer_opt_update,outer_get_params,settings):

    unroll_eta_tp1 = unroll_fun
    theta_apply = policy_net
    lifetime_discount = settings.lifetime_discount
    baseline_cost = settings.baseline_cost
    outer_entropy_cost = settings.outer_entropy_cost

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
                all_r_ex.append(rollout.reward[:-1])
                all_lifetime_discount.append(rollout.lifetime_discount[:-1])
                all_masks.append(rollout.lifetime_discount[:-1])
                all_action.append(rollout.action[:-1])
                logits = theta_apply(learner_state.theta, rollout.observation[:-1])
                all_logits.append(logits)

                (unused_r_in, v_lifetime), core_state = unroll_eta_tp1(eta, core_state, rollout.observation)
                all_v_lifetime.append(v_lifetime[:-1])
                bootstrap_value_v_lifetime = v_lifetime[-1]
                learner_state = inner_update(learner_state, eta, rollout)
            # Compute lifetime return and advantage.

            all_r_ex = jnp.concatenate(all_r_ex)
            all_lifetime_discount = jnp.concatenate(all_lifetime_discount)
            lifetime_return = discounted_return_fn(
            r_t=all_r_ex,
            discount_t=all_lifetime_discount*lifetime_discount,
            v_t=bootstrap_value_v_lifetime)
            all_v_lifetime = jnp.concatenate(all_v_lifetime).squeeze()
            lifetime_advantage = lifetime_return - all_v_lifetime

            valid_logits = jnp.concatenate(all_logits[1:])
            valid_action = jnp.concatenate(all_action[1:])
            pg_mask = jnp.concatenate(all_masks[1:])
            valid_lifetime_advantage = lifetime_advantage[-len(valid_logits):].squeeze()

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
            return pg_loss + baseline_cost * baseline_loss + outer_entropy_cost * entropy_loss
        # jax.grad is a JAX primitive which derives the gradient of a function.
        eta = meta_learner_state.eta
        dm_deta = jax.grad(outer_loss)(eta, learner_state, rollouts)
        #dm_deta = tree.map_structure(lambda e: -e,dm_deta)
        # outer_opt_update updates the optimiser statistics.
        opt_state = meta_learner_state.opt_state
        new_opt_state = outer_opt_update(0,dm_deta, opt_state)
        #new_eta = tree.map_structure(lambda p, u: p + u, eta, update)
        new_eta = outer_get_params(new_opt_state)
        new_meta_learner_state = MetaLearnerState(
        eta=new_eta,opt_state=new_opt_state,
        )
        return new_meta_learner_state, dm_deta
    return outer_update
# %%
