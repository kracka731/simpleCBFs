import numpy as np
import jax.numpy as jnp
import jax
from jax import grad
from cbf_utils import *
from scipy.special import erfinv
from jax import random

"""
Used reference:
    'Belief Control Barrier Functions for Risk-Aware Control' 
    - Matti Vahs, Christian Pek, Jana Tumova 
    - https://ieeexplore.ieee.org/abstract/document/10310096
"""

DEFAULT_V_MAX = 2
DEFAULT_W_MAX = DEFAULT_V_MAX
DEFAULT_L = 1 # distance between wheel axles
DEFAULT_PHI_MAX = 20 * np.pi / 180 # convert 30 deg to radians
DEFAULT_RR = 0.5 # robot radius
Q_MAT = jnp.diag(jnp.array([0.1, 0.1, 0.005])**2) # motion noise
R_MAT = jnp.diag(jnp.array([0.2, 0.2, 0.1])**2) # observation noise
DELTA = 0.05 # probability of being outside the safe set
LOOKAHEAD_D = 0.3 # look-ahead distance
H = jnp.eye(3)


class BeliefCBF:
    """
    Belief Control Barrier Function - CBF for system with uncertain state
    """

    def __init__(self, alpha, beta:float, n_x:int, sys_model, Q, delta:float=DELTA):
        """
        The BCBF is based on a half-space constraint in the form alpha.T @ X >= beta, where X is the state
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
        self.jacob = lambda mean, U: (sys_model.other_jacob(mean, U), Q)
        self.Xdot = lambda mean, U: sys_model.Xdot(mean, U)
        self.epsilon = 0.001

        self.safe_prob = 1 - self.delta # the percent of the probability mass within the safe set 
        self.cbf_gain = 100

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

    def something(self, covar_var) -> float:
        return jnp.sqrt(2 * self.alpha.T @ covar_var @ self.alpha)

    def h_b(self, b) -> float: 
        """Compute the base-level belief CBF function based on the Value-at-Risk (VaR)"""
        mean, covar = self.extract_mean_covar(b)

        alphaT = self.alpha.T

        constraint = alphaT @ mean - self.beta 
        sqrt = self.something(covar)

        VaR = constraint - erfinv(1 - 2*self.delta) * sqrt
        return VaR

    # def xi(self, covar_pred, covar): 
    #     return erfinv(1 - 2*self.delta) * (self.something(covar_pred) - self.something(covar))

    # def gamma(self, V, covar_pred, covar):
    #     sqrt = self.something(V)
    #     err = erfinv(1 - 2*self.epsilon)
    #     min_gamma = sqrt * err * self.xi(covar_pred, covar)
    #     return min_gamma

    # def h_tilde_b(self, b, covar_pred, V):
    #     return self.h_b(b) - self.gamma(V, covar_pred, covar)

    def h_b_dot(self, b, U):
        """h_b_dot = ∇h_b @ b_dot"""
        grad_h_b = grad(self.h_b)
        b_dot = self.b_dot(b, U)

        # print(f"in h_b_dot: belief {b}, U {U}, b_dot {b_dot}")
        h_b_dot = jnp.matmul(grad_h_b(b), b_dot)

        # other implementation via JVP (Jacobian-vector product)
        # _, h_b_dot = jax.jvp(self.h_b, primals=(b,), tangents=(b_dot,))

        return h_b_dot

    def cbf_complete(self, b, U):
        # h_r2 = h_ddot + coeffs^T @ [h  h_dot] >= 0

        # TODO; fix how coeffs (roots) are found
        roots = jnp.array([-0.75]) 
        coeffs = self.cbf_gain*jnp.poly(roots)

        # jax.debug.print(f"coeffs: {coeffs}")
        # b_dot = self.b_dot(b, U)
        h_dot = self.h_b_dot(b, U)
        grad_h_dot = grad(self.h_b_dot)
        # _, h_ddot = jax.jvp(self.h_b_dot, primals=(b, U), tangents=(b_dot,))
        h_ddot = jnp.matmul(grad_h_dot(b, U), self.b_dot(b, U))
        return h_ddot + coeffs.T @ jnp.array([h_dot, self.h_b(b)])

KEY = random.PRNGKey(0)
KEY, SUBKEY = random.split(KEY)

class EKF:
    def __init__(self, sys_model, x0, dt=0.1, H=H, Q=Q_MAT, R=R_MAT):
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
        self.x0 = x0
        self.n_x = sys_model.n_x
        self.dt = dt
        self.H = H 
        self.Q = Q 
        self.R = R 

        # Initialize belief 
        self.mean = self.x0  # mean of estimated state 
        self.covar = jnp.diag(jnp.array([0.1, 0.1, 0.05])**2)  # covariance of estimated state
        self.mean_pred = self.mean  # prediction of next mean 
        self.covar_pred = self.covar  # prediction of next covariance

    def predict_belief(self, U, dt):
        """
        Predict the belief based on the applied control input, change in time (dt), and system model
        """
        motion_noise = np.random.normal(np.zeros(self.n_x), np.diagonal(Q_MAT), size=self.n_x)
        x_dot = self.sys_model.Xdot(self.mean, U) + motion_noise
        # mean_pred = mean + x_dot * dt
        self.mean_pred = self.mean + x_dot*self.dt

        # covar_change = A covar + covar A^T + Q
        A = self.sys_model.other_jacob(self.mean, U)
        update = A @ self.covar + self.covar @ A.T + self.Q
        self.covar_pred = self.covar + update*self.dt

    def update_belief(self, observation):
        """update belief based on observation / measurement"""
        # z = l(x) + v where v is observation noise from Gaussian distribution (0, R)
        z = observation + np.random.normal(np.zeros(self.n_x), np.diagonal(self.R), size=self.n_x)
        H_t = self.H.T
        #TODO: for more complicated systems, H is the jacobian of measurement function wrt state vec

        # Mean innovation = z - l(mean_pred)
        m_innov = z - (self.H @ self.mean_pred) #.reshape(self.n_x)

        # Covariance innovation
        innov = self.H @ self.covar_pred @ H_t + self.R # difference between current pred and current observation
        
        # handle degenerate cases
        if jnp.linalg.norm(innov) < 1e-8:
            innov_inv = jnp.zeros_like(innov)
        else:
            innov_inv = jnp.linalg.pinv(innov)

        # Calc Kalman gain
        self.K = self.covar_pred @ H_t @ innov_inv 
        # TODO: look into paper, see why this works
        # Innovation covariance
        self.V = self.K @ (innov) @ (self.K.T) # random var that accounts for mean innovation

        # Actually update belief 
        self.mean = self.mean_pred + (self.K @ m_innov) # posterior mean, mu^+
        self.covar = (jnp.eye(self.n_x) - (self.K @ self.H)) @ self.covar_pred

    def get_belief(self): 
        """Returns the current belief / state estimate"""
        return self.mean, self.covar

    