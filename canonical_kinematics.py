import numpy as np
import jax.numpy as jnp
import jax
import jax.lax as lax
from cbf_utils import *

DEFAULT_V_MAX = 2
DEFAULT_W_MAX = np.pi/2
DEFAULT_L = 1 # distance between wheel axles
DEFAULT_PHI_MAX = 20 * np.pi / 180 # convert 20 deg to radians
DEFAULT_RR = 0.5 # robot radius

class CanonicalKinematics:
    """
    Canonical, simplified kinematics model for nonholonomic mobile robots. 
    State vector X is of the following form, where x and y are the robot's location 
    and theta is the robot's heading angle: 
        X (np.ndarray): [x, y, theta]
    By default, the control input is based off the linear velocity (v) and change in 
    steering angle (w): 
        U (np.ndarray): [v, w]
    """

    def __init__(self, x0=np.array([0.,0.,0.]), robot_r=DEFAULT_RR, v_min:float=-DEFAULT_V_MAX, v_max:float=DEFAULT_V_MAX):
        """
        Args:
            v_min (float): min forward velocity
            v_max (float): max forward velocity"""
        self.kinematics_type = "unspecified"
        self.n_x:int = 3 # State vector dimensions 
        self.n_u:int = 2 # Control vector dimensions 
        self.v_min = v_min
        self.v_max = v_max
        self.robot_r = robot_r # robot radius 
        self.x0 = x0 # initial state, (3,)
        self.k1 = 0.3  # lin velocity gain
        self.k2 = 1.   # ang velocity gain 
        self.k3 = 1.2  # lin velocity gain when close to goal 

    def set_goal(self, x_ref:np.ndarray):
        """
        Set a reference state for controller to work towards.
        Args:
            x_ref (np.ndarray): (3,) goal or reference state
        """
        self.x_ref = x_ref

    def get_state_dims(self):
        return self.n_x, self.n_u, self.v_min, self.v_max

    def Xdot(self, X, U): 
        """ X' = g(x) @ [v, w]"""
        g = jnp.array([[jnp.cos(X[2]),0],
                      [jnp.sin(X[2]),0],
                      [0,           1]])
        return g @ U

    def u_nom(self, X):
        """Nominal controller"""
        # jax.debug.print(f"X: {X} x_ref: {self.x_ref}")
        e = self.x_ref - X
        # jax.debug.print(f"current error: {e}")
        th = X[2]
        e_x, e_y = e[0], e[1]
        e_dist = jnp.hypot(e_x, e_y) 
        # jax.debug.print(f"e_dist: {e_dist}")
        # print(f"e_dist (non jax) {e_dist}, casted: {type(e_dist)}")

        alpha = jnp.atan2(e_y, e_x) # angle robot should be at to point towards goal 
        e_th = jnp.atan2(jnp.sin(alpha - th),  jnp.cos(alpha - th)) # change in angle to point towards goal

        def good_angle():
            v = e_dist * jnp.cos(e_th) 

            # Prevent velocity from getting too low as robot approaches goal - TODO: find a better way of doing this
            close = lambda: self.k3 * v 
            far = lambda: self.k1 * v
            # v = lax.cond((e_dist < 1) & (e_dist > 0.15), close, far) 
            v = lax.cond((e_dist < 1) & (e_dist > 0.1), close, far) 
            return v
        bad_angle = lambda: 0.

        v = lax.cond(abs(e_th) < np.pi/2, good_angle, bad_angle)

        w = self.k2 * e_th 
        w = lax.cond((v < 1) & (v > 0), lambda: w * v, lambda: w)
        return jnp.round(jnp.array([v, w]), decimals=4)


class Unicycle(CanonicalKinematics):
    def __init__(self, x0=np.array([0.,0.,0.]), robot_r=DEFAULT_RR, r:float=1, w_max:float=DEFAULT_W_MAX, v_min:float=-DEFAULT_V_MAX, v_max:float=DEFAULT_V_MAX):
        """
        Args:
            r (float): wheel radius 
            w_max (float): max heading direction turn speed
        """
        super().__init__(x0=x0, robot_r=robot_r, v_min=v_min, v_max=v_max)
        self.kinematics_type = "unicycle"
        self.r = r
        self.w_max = w_max
        self.k1 = 0.3  # lin velocity gain
        self.k2 = 1.   # ang velocity gain 
        self.k3 = 1.2  # lin velocity gain when close to goal 

    def convert_control_inputs(self, v, w):
        """
        Convert evaluated control inputs to control inputs suited toward 
        unicycle kinematics. 
        Args:
            v (float): forward linear velocity 
            w (float): rate of rotation (rad/s)
        Returns:
            (jnp.ndarray): a (2,) vector representing the control input. 
                u1 is the forward linear velocity. u2 is the rate of rotation
        """
        u1 = jnp.clip((v / self.r), self.v_min, self.v_max)
        u2 = jnp.clip(w, -self.w_max, self.w_max)
        return jnp.array([u1, u2])

    def Xdot(self, X, U): 
        """ X' = g(x) @ [v, w]"""
        g = jnp.array([[self.r*jnp.cos(X[2]),0],
                      [self.r*jnp.sin(X[2]),0],
                      [0,                  1]])
        return g @ U

    def u_nom(self, X):
        U_nom = super().u_nom(X)
        U_nom = self.convert_control_inputs(U_nom[0], U_nom[1])
        return U_nom


class Bicycle(CanonicalKinematics):
    def __init__(self, x0=np.array([0.,0.,0.]), robot_r=DEFAULT_RR, l:float=DEFAULT_L, phi_max:float=DEFAULT_PHI_MAX):
        """
        Kinematics model for Bicycle OR Ackerman system.
        Args:
            l (float): distance between axles of front/rear wheel(s)
            phi_max (float): max deflection angle of front steering wheel(s) 
                relative to robot heading direction theta
        """
        super().__init__(x0=x0, robot_r=robot_r)
        self.kinematics_type = "bicycle"
        self.l = l  
        self.phi_max = phi_max
        self.w_max = lambda v: 0.5*v
        self.k1 = 0.3  # lin velocity gain
        self.k2 = 1.   # ang velocity gain 
        self.k3 = 1.2  # lin velocity gain when close to goal 

    def convert_control_inputs(self, v, w):
        """
        Convert evaluated control inputs to control inputs suited toward 
        bicycle/Ackerman kinematics. 
        Args:
            v (float): forward linear velocity relative to rear wheel(s)
            w (float): rate of rotation (rad/s)
        Returns:
            (jnp.ndarray): a (2,) vector representing the control input. 
                u1 is the forward linear velocity. u2 is the instantaneously-set 
                steering angle (phi) of the front wheel(s)
        """
        v = u1 = jnp.clip(v, self.v_min, self.v_max)
        u2 = jnp.clip(jnp.atan2(self.l * w, v), -self.phi_max, self.phi_max)
        return jnp.array([u1, u2])

    def Xdot(self, X, U): 
        """ X' based on control input [v, phi]"""
        th = X[2]
        v, phi = U[0], U[1]
        return jnp.array([v*jnp.cos(th),
                         v*jnp.sin(th), 
                         v*jnp.tan(phi)/self.l])
   

    def u_nom(self, X):
        self.k1 = 0.3
        self.k2 = 1 

        U_nom = super().u_nom(X)
        U_nom = self.convert_control_inputs(U_nom[0], U_nom[1])
        return U_nom


# TODO: Differential drive model