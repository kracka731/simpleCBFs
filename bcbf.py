import numpy as np
import jax.numpy as jnp
import jax
from jax.scipy.stats import norm
from jax import grad
from cbf_utils import *
from scipy.special import erfinv
from jax import random
from functools import partial

"""
Used references:
    'Belief Control Barrier Functions for Risk-Aware Control' 
    - Matti Vahs, Christian Pek, Jana Tumova 
    - https://ieeexplore.ieee.org/abstract/document/10310096

    'Belief Space Control of Safety-Critical Systems Under State-
    Dependent Measurement Noise'
    - Rohan Walia, Mitchell Black, Andrew Schoer, Kevin Leahy
    - https://ieeexplore.ieee.org/abstract/document/11615401 
"""

DEFAULT_V_MAX = 2
DEFAULT_W_MAX = DEFAULT_V_MAX
DEFAULT_L = 1 # distance between wheel axles
DEFAULT_PHI_MAX = 20 * np.pi / 180 # convert 30 deg to radians
DEFAULT_RR = 0.5 # robot radius
Q_MAT = jnp.diag(jnp.array([0.1, 0.1, 0.005])**2) # motion noise
# R_MAT = jnp.diag(jnp.array([0.4, 0.4, 0.2])**2) # observation noise
DELTA = 0.001 # probability of being outside the safe set
LOOKAHEAD_D = 0.3 # look-ahead distance
H = jnp.eye(3)
BUFFER = 0.2

NOISE_LEVEL = "High"
NOISE_LEVEL = "Low"
if NOISE_LEVEL == "High":
    R_MAT = jnp.diag(jnp.array([0.4, 0.4, 0.2])**2)

elif NOISE_LEVEL == "Low":
    R_MAT = jnp.diag(jnp.array([0.2, 0.2, 0.1])**2)
CBF_GAIN = 0.2
C1 = 0.45
C2 = 1.  


class CBF:
    def __init__(self, alpha, beta:float, n_x:int, sys_model, Q=Q_MAT, delta:float=DELTA):
        """
        This CBF formulation is based on a half-space constraint in the form alpha.T @ X >= beta, where X is the state
        Args:
            alpha (jnp.ndarray): linear gain 
            beta (float): constant 
            delta (float): probability of failing the safety condition
            n_x (int): state space dimensions
        """
        self.alpha = alpha
        self.beta = beta
        self.delta = delta
        self.n_x = n_x
        self.jacob = lambda mean, U: (jax.jacfwd(sys_model.Xdot, argnums=0)(mean, U), Q)
        self.Xdot = lambda mean, U: sys_model.Xdot(mean, U)

    def set_alpha(self, alpha):
        self.alpha = alpha

    def get_belief_vec(mean, covar):
        """Get belief vector b = [mean vec(covar)]^T"""
        vec_covar = jnp.diagonal(covar)
        return jnp.concatenate([mean, vec_covar])

    def extract_mean_covar(self, b):
        mean = b[:self.n_x]
        vec_covar = b[self.n_x:]
        covar = jnp.diag(vec_covar)
        return mean, covar

    def b_dot(self, b, U):
        mean, covar = self.extract_mean_covar(b)
        mean_dot = self.Xdot(mean, U)

        # TODO: double check: is jacobian same as motion model for these kinematics? 
        # A = jacobian of noise-free motion model (x_dot = f(x) + g(x)u ) evaluated at current mean 
        A, Q = self.jacob(mean, U)
        covar_dot = A @ covar + covar @ A.T + Q
        # upper_tri_indices = jnp.triu_indices(covar_dot.shape[0]) 
        # vec_covar_dot = covar_dot[upper_tri_indices]
        vec_covar_dot = jnp.diagonal(covar_dot)
        # return mean_dot, vec_covar_dot
        return jnp.concatenate([mean_dot, vec_covar_dot])

class BeliefCBF(CBF):
    """
    Belief Control Barrier Function - CBF for system with uncertain state
    """

    def __init__(self, alpha, beta:float, n_x:int, sys_model, Q=Q_MAT, delta:float=DELTA):
        """
        The BCBF is based on a half-space constraint in the form alpha.T @ X >= beta, where X is the state
        Args:
            alpha (jnp.ndarray): linear gain 
            beta (float): constant 
            delta (float): probability of failing the safety condition
            n_x (int): state space dimensions
        """
        super().__init__(alpha, beta, n_x, sys_model, Q, delta)
        self.epsilon = 0.001
        self.safe_prob = 1 - self.delta # the percent of the probability mass within the safe set 
        self.cbf_gain = CBF_GAIN

    def something(self, covar_var) -> float:
        return jnp.sqrt(2 * self.alpha.T @ covar_var @ self.alpha)

    def h_b(self, b, U, obs_x) -> float: 
        """Compute the base-level belief CBF function based on the Value-at-Risk (VaR)"""
        mean, covar = self.extract_mean_covar(b)

        constraint = self.alpha.T @ (mean - obs_x) - self.beta 
        sigma_mod = self.something(covar)

        VaR = constraint - erfinv(1 - 2*self.delta) * sigma_mod
        return VaR
        #TODO: VaR vs CVaR?
        # q_delta = norm.ppf(self.delta) # delta quantile of standard normal distribution

        # f = norm.pdf(q_delta)

        # CVaR = constraint - (sigma_mod*f)/self.delta # THIS IS FOR THE LOWER LEFT QUANTILE, DIFFERENT FROM bPOE SOURCE BUT CONSISTENT WITH BCBF
        # return CVaR.squeeze()

    # def xi(self, covar_pred, covar): 
    #     return erfinv(1 - 2*self.delta) * (self.something(covar_pred) - self.something(covar))

    # def gamma(self, V, covar_pred, covar):
    #     sqrt = self.something(V)
    #     err = erfinv(1 - 2*self.epsilon)
    #     min_gamma = sqrt * err * self.xi(covar_pred, covar)
    #     return min_gamma

    # def h_tilde_b(self, b, covar_pred, V):
    #     return self.h_b(b) - self.gamma(V, covar_pred, covar)

    def h_b_dot(self, b, U, obs_x):
        """h_b_dot = ∇h_b @ b_dot"""
        # grad_h_b = grad(self.h_b)
        b_dot = self.b_dot(b, U)

        # print(f"in h_b_dot: belief {b}, U {U}, b_dot {b_dot}")
        # h_b_dot = jnp.matmul(grad_h_b(b, U), b_dot)

        # other implementation via JVP (Jacobian-vector product)
        _, h_b_dot = jax.jvp(self.h_b, primals=(b, U, obs_x), tangents=(b_dot, jax.lax.stop_gradient(U), jax.lax.stop_gradient(obs_x)))

        return h_b_dot

    def cbf_complete(self, b, U, obs_x):
        """h_r2 = h_ddot + coeffs^T @ [h  h_dot] >= 0"""

        # TODO; fix how coeffs (roots) are found
        coeffs = self.cbf_gain*jnp.array([C1, C2]) # [0.5, 1.2]

        # h = low-level distance-based cbf
        h = self.h_b(b, U, obs_x)

        # h_dot = next level, considers velocity
        b_dot = self.b_dot(b, U)

        # NEW METHOD
        # h_dot_ = lambda b, U, obs_x: jax.jvp(self.h_b, primals=(b, U, obs_x), tangents=(b_dot, jax.lax.stop_gradient(U), jax.lax.stop_gradient(obs_x)))[1]
        # h_dot = h_dot_(b, U, obs_x)
        # _, h_ddot = jax.jvp(h_dot_, primals=(b, U, obs_x), tangents=(b_dot, jax.lax.stop_gradient(U), jax.lax.stop_gradient(obs_x)))
        
        # OLD METHOD
        h_dot = self.h_b_dot(b, U, obs_x)
        _, h_ddot = jax.jvp(self.h_b_dot, primals=(b, U, obs_x), tangents=(b_dot,jax.lax.stop_gradient(U), jax.lax.stop_gradient(obs_x)))

        h_tot = h_ddot + coeffs.T @ jnp.array([h_dot, h])

        # debugprint = lambda: jax.debug.print("h_tot: {}, h_ddot: {}, h_dot: {}, h: {}", h_tot, h_ddot, h_dot, h)
        # debug = lambda: None
        # jax.lax.cond(jnp.linalg.norm(b[:self.n_x-1] - obs_x[:-1]) < 1.1, debugprint, debug)
        return h_tot


class EKF:
    def __init__(self, sys_model, x0, dt=0.1, l=None, H=H, Q=Q_MAT, R=R_MAT):
        """
        State estimator - Extended Kalman Filter. Operates off a belief b = (mean, covariance). 
        Args:
            sys_model: system model 
            x0 (jnp.ndarray): the initial state 
            n_x (int): state space dimension
            dt (float): timestep 
            H (jnp.ndarray): observation model Jacobian - maps true state into observed space
            Q (jnp.ndarray): matrix modeling motion noise with Gaussian distribution 
            R (jnp.ndarray): matrix modeling observation noise with Gaussian distribution             
        """
        self.sys_model = sys_model 
        self.n_x = sys_model.n_x
        self.dt = dt
        self.l = l if l is not None else lambda x: H @ x
        self.H = H 
        self.Q = Q 
        self.R = R 

        # Initialize belief 
        self.mean = x0  # mean of estimated state 
        self.covar = 0.1 * jnp.eye(self.n_x)  # covariance of estimated state
        self.mean_pred = self.mean  # prediction of next mean 
        self.covar_pred = self.covar  # prediction of next covariance

    @partial(jax.jit, static_argnums=0) 
    def _predict_belief(self, mean, covar, U):
        """
        Predict the belief based on the applied control input and system model
        """
        # mean prediction
        x_dot = self.sys_model.Xdot
        mean_pred = mean + x_dot(mean, U) * self.dt
        mean_pred = jnp.round(mean_pred, decimals=4)

        # covar prediction 
        # covar_dot = A covar + covar A^T + Q
        A = jax.jacfwd(x_dot, argnums=0)(mean, U) # Jacobian of system model
        covar_dot = A @ covar + covar @ A.T + self.Q
        covar_pred = covar + covar_dot*self.dt
        covar_pred = jnp.round(covar_pred, decimals=4)
        return mean_pred, covar_pred

    def predict_belief(self, U):
        self.mean_pred, self.covar_pred = self._predict_belief(self.mean, self.covar, U)

    def update_belief(self, observation):
        """update belief based on observation / measurement"""
        # z = l(x) + v where v is observation noise from Gaussian distribution (0, R)
        z = self.l(observation) #+ np.random.normal(np.zeros(self.n_x), np.diagonal(self.R), size=self.n_x)
        H_t = self.H.T
        #TODO: for more complicated systems, H is the jacobian of measurement function wrt state vec

        # Mean innovation
        m_innov = z - self.l(self.mean_pred) 

        # Covariance innovation
        c_innov = self.H @ self.covar_pred @ H_t + self.R # difference between current pred and current observation

        # handle degenerate cases
        if jnp.linalg.norm(c_innov) < 1e-8:
            innov_inv = jnp.zeros_like(c_innov)
        else:
            innov_inv = jnp.linalg.pinv(c_innov)

        # Calc Kalman gain
        self.K = self.covar_pred @ H_t @ innov_inv 
        # Innovation covariance
        self.V = self.K @ (c_innov) @ (self.K.T) # random var that accounts for mean innovation

        # Actually update belief 
        self.mean = self.mean_pred + (self.K @ m_innov) # posterior mean, mu^+
        self.covar = (jnp.eye(self.n_x) - (self.K @ self.H)) @ self.covar_pred
        self.mean = jnp.round(self.mean, decimals=4)
        self.covar = jnp.round(self.covar, decimals=4)

    def get_belief(self): 
        """Returns the current belief / state estimate"""
        return self.mean, self.covar

class GEKF(EKF):
    def __init__(self, sys_model, x0, mean_u, covar_u, mean_v, covar_v, dt=0.1, H=H, Q=Q_MAT, R=R_MAT):
        """
        State estimator - Generalized Extended Kalman Filter. Operates off a belief b = (mean, covariance). 
        It accomodates state-dependent noise by modeling measurement noise as a linear function of the state.
        Args:
            sys_model: system model 
            x0 (jnp.ndarray): the initial state 
            n_x (int): state space dimension
            dt (float): timestep 
            H (jnp.ndarray): observation model Jacobian - maps true state into observed space
            Q (jnp.ndarray): matrix modeling motion noise with Gaussian distribution 
            R (jnp.ndarray): matrix modeling observation noise with Gaussian distribution             
        """
        super().__init__(sys_model=sys_model, x0=x0, dt=dt, H=H, Q=Q, R=R)
        self.mean_u = mean_u
        self.covar_u = covar_u
        self.mean_v = mean_v
        self.covar_v = covar_v
    
    def update_belief(self, observation):
        """update belief based on observation / measurement"""
        # Process observation and predicted mean via observation model
        z = self.l(observation)
        l_mean_pred = self.l(self.mean_pred)
        noise_mean_factor = 1 + self.mean_u

        # Estimate the observation prediction 
        observation_pred = noise_mean_factor * l_mean_pred + self.mean_v 

        # mean and covariance innovation
        m_innov = z - observation_pred
        c_innov = self.H @ self.covar_pred @ self.H.T 

        M = jnp.diag(c_innov + (l_mean_pred @ l_mean_pred.T))
        S = (noise_mean_factor**2 * c_innov) + (self.covar_u**2 * M) + self.R

        K = noise_mean_factor * self.covar_pred @ self.H.T @ jnp.linalg.pinv(S)

        

        # Update state estimate
        self.mean = self.mean_pred + K @ m_innov
        self.covar = self.covar_pred - noise_mean_factor * K @ self.H @ self.covar_pred

class HOCBF(CBF):
    def __init__(self, alpha, beta:float, n_x:int, sys_model):
        super().__init__(alpha, beta, n_x, sys_model)

    def cbf_complete(self, b, U):
        X = b[:self.n_x]
        # CBF parameters to tune
        alpha_1:float = 0.1
        alpha_2:float = 0.1

        h_0 = lambda x: jnp.round(jnp.dot(self.alpha.T, x) - self.beta, decimals=4)
        x_dot = self.Xdot(X, U)

        # Method 1
        # h_1 = lambda x, u: jnp.dot(jax.grad(h_0)(x),    self.Xdot(x, u)) + alpha_1 * h_0(x)
        # h_2 = lambda x, u: jnp.dot(jax.grad(h_1)(x, u), self.Xdot(x, u)) + alpha_2 * h_1(x, u)

        # Method 2
        h_0_ = h_0(X)
        _, h_0_dot = jax.jvp(h_0, primals=(X,), tangents=(x_dot,))

        h_1 = lambda x, u: h_0_dot + alpha_1 * h_0_
        h_1_ = h_1(X, U)
        _, h_1_dot = jax.jvp(h_1, primals=(X, U), tangents=(x_dot, jax.lax.stop_gradient(U)))
        h_2 = h_1_dot + alpha_2 * h_1_

        # jax.debug.print("h_2: {}, {}, {}", h_2, h_1_, h_0_)
        # jax.debug.print("h_1: {}", h_1_)
        # jax.debug.print("h_0: {}", h_0_)

        return h_2

class ECBF(CBF):
    def __init__(self, alpha, beta:float, n_x:int, sys_model):
        super().__init__(alpha, beta, n_x, sys_model)
        self.cbf_gain = CBF_GAIN

    def b_dot(self, b, U):
        mean, covar = self.extract_mean_covar(b)
        mean_dot = self.Xdot(mean, U)

        # TODO: double check: is jacobian same as motion model for these kinematics? 
        # A = jacobian of noise-free motion model (x_dot = f(x) + g(x)u ) evaluated at current mean 
        A, Q = self.jacob(mean, U)
        covar_dot = A @ covar + covar @ A.T + Q
        # upper_tri_indices = jnp.triu_indices(covar_dot.shape[0]) 
        # vec_covar_dot = covar_dot[upper_tri_indices]
        vec_covar_dot = jnp.diagonal(covar_dot)
        no_covar = jnp.zeros_like(vec_covar_dot)
        # return mean_dot, vec_covar_dot
        return jnp.concatenate([mean_dot, vec_covar_dot])

    def h_b(self, b, U, obs_x) -> float: 
        """Compute the base-level belief CBF function based on the Value-at-Risk (VaR)"""
        mean, covar = self.extract_mean_covar(b)

        constraint = self.alpha.T @ (mean - obs_x) - self.beta - BUFFER
        return constraint

    def h_b_dot(self, b, U, obs_x):
        """h_b_dot = ∇h_b @ b_dot"""
        # grad_h_b = grad(self.h_b)
        b_dot = self.b_dot(b, U)
        # other implementation via JVP (Jacobian-vector product)
        _, h_b_dot = jax.jvp(self.h_b, primals=(b, U, obs_x), tangents=(b_dot, jax.lax.stop_gradient(U), jax.lax.stop_gradient(obs_x)))

        return h_b_dot

    def cbf_complete(self, b, U, obs_x):
        """h_r2 = h_ddot + coeffs^T @ [h  h_dot] >= 0"""

        # TODO; fix how coeffs (roots) are found
        coeffs = self.cbf_gain*jnp.array([C1, C2])

        # h = low-level distance-based cbf
        h = self.h_b(b, U, obs_x)

        # h_dot = next level, considers velocity
        b_dot = self.b_dot(b, U)

        h_dot = self.h_b_dot(b, U, obs_x)
        _, h_ddot = jax.jvp(self.h_b_dot, primals=(b, U, obs_x), tangents=(b_dot,jax.lax.stop_gradient(U), jax.lax.stop_gradient(obs_x)))

        h_tot = h_ddot + coeffs.T @ jnp.array([h_dot, h])

        # debugprint = lambda: jax.debug.print("h_tot: {}, h_ddot: {}, h_dot: {}, h: {}", h_tot, h_ddot, h_dot, h)
        # debug = lambda: None
        # jax.lax.cond(jnp.linalg.norm(b[:self.n_x-1] - obs_x[:-1]) < 1.1, debugprint, debug)
        return h_tot