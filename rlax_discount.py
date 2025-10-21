


import chex
import jax.numpy as jnp
from rlax._src import base

Array = chex.Array
Numeric = chex.Numeric




def discount_rewards(rewards, gamma=0.99):
    # discounts them more the further along they are in the vector (are these supposed to be future steps and the first is right now?)
    r = np.array([gamma**i * rewards[i] for i in range(len(rewards))])
    # Reverse the array direction for cumsum and then
    # revert back to the original order
    r = r[::-1].cumsum()[::-1]
    # so this is expected cumulative reward of taking the specific action(reward)?
    return r - r.mean()  # non-standard is subtract the mean of the rewards at the end.


def lambda_returns(r_t, discount_t, v_t, lambda_ = 1.):

  """
  Estimated return are then often used to define a td error, e.g.:  ρₜ(Gₜ - vₜ).
  See "Reinforcement Learning: An Introduction" by Sutton and Barto.
  (http://incompleteideas.net/sutton/book/ebook/node74.html).
  Args:
    r_t: sequence of rewards rₜ for timesteps t in [1, T].
    discount_t: sequence of discounts γₜ for timesteps t in [1, T].
    v_t: sequence of state values estimates under π for timesteps t in [1, T].
    lambda_: mixing parameter; a scalar or a vector for timesteps t in [1, T].
  Returns:
    Multistep lambda returns.
  """
  chex.assert_rank([r_t, discount_t, v_t, lambda_], [1, 1, 1, {0, 1}])
  chex.assert_type([r_t, discount_t, v_t, lambda_], float)

  # If scalar make into vector.
  lambda_ = jnp.ones_like(discount_t) * lambda_

  # Work backwards to compute `G_{T-1}`, ..., `G_0`.
  returns = []
  g = v_t[-1]
  for i in jnp.arange(v_t.shape[0] - 1, -1, -1):
    #
    g = r_t[i] + discount_t[i] * ((1-lambda_[i]) * v_t[i] + lambda_[i] * g)
    returns.insert(0, g)

  return jnp.array(returns)



# Links to Sutton book, TD Predictions: Does it make sense to use a discount fn from this chapter for policy gradients?
# check in book


def discounted_returns(r_t, discount_t, v_t):

  """Calculates a discounted return from a trajectory.
  The returns are computed recursively, from `G_{T-1}` to `G_0`, according to:
    Gₜ = rₜ₊₁ + γₜ₊₁ Gₜ₊₁.
  See "Reinforcement Learning: An Introduction" by Sutton and Barto.
  (http://incompleteideas.net/sutton/book/ebook/node61.html).
  Args:
    r_t: reward sequence at time t.
    discount_t: discount sequence at time t.
    v_t: value sequence or scalar at time t.
  Returns:
    Discounted returns.
  """
  chex.assert_rank([r_t, discount_t, v_t], [1, 1, {0, 1}])
  chex.assert_type([r_t, discount_t, v_t], float)

  # If scalar make into vector.
  bootstrapped_v = jnp.ones_like(discount_t) * v_t
  return lambda_returns(r_t, discount_t, bootstrapped_v, lambda_=1.)
