import numpy as np
from jax import jacobian as jjacobian
import jax.numpy as jnp
import jax
import jax.lax as lax
from cbf_utils import *

DEFAULT_V_MAX = 2
DEFAULT_W_MAX = DEFAULT_V_MAX
DEFAULT_L = 1
DEFAULT_PHI_MAX = 20 * np.pi / 180 # convert 30 deg to radians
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

    def __init__(self, robot_r=DEFAULT_RR, v_min:float=-DEFAULT_V_MAX, v_max:float=DEFAULT_V_MAX):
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
        self.x0 = np.array([0.0,0.0,0.0]) # initial state, (3,)
        self.k1 = 0.3 
        self.k2 = 1

    def set_goal(self, x_ref:np.ndarray):
        """
        Set a reference state for controller to work towards.
        Args:
            x_ref (np.ndarray): (3,) goal or reference state
        """
        self.x_ref = x_ref

    def get_state_dims(self):
        return self.n_x, self.n_u, self.v_min, self.v_max

    def jacobian(self, X):
        """Noise-free motion model Jacobian at state X"""
        # j = jjacobian(self.Xdot)(X)
        j = jnp.array([[np.cos(X[2]),0],
                      [np.sin(X[2]),0],
                      [0,           1]])
        return j

    def other_jacob(self, X, U):
        #TODO: this, over I? times dt?
        th = X[2]; v = U[0]
        return jnp.array([[0, 0, -v*jnp.sin(th)],
                         [0, 0,  v*jnp.cos(th)],
                         [0, 0, 1]])

    def Xdot(self, X, U): 
        """ X' = g(x) @ [v, w]"""
        g = jnp.array([[jnp.cos(X[2]),0],
                      [jnp.sin(X[2]),0],
                      [0,           1]])
        return g @ U

    def cbf(self, X, U, ox, oy, obs_r):
        """
        Evaluate a high-order CBF based on obstacle avoidance of a single,
        static, circular object.
        Args: 
            X (jnp.ndarray): (3,) current state 
            U (jnp.ndarray): (2,) control input
            ox (float): obstacle x coordinate
            oy (float): obstacle y coordinate
            obs_r (float): obstacle radius
        """
        # Extract info
        x, y, th = X[0], X[1], X[2]
        v, w = U[0], U[1]
        x_e = x - self.x_ref[0]
        y_e = y - self.x_ref[1]

        # CBF parameters to tune
        alpha_1:float = 10 
        alpha_2:float = 10 

        # Define helper functions for each stage of HOCBF evaluation 
        def h_0(X):
            """Define Safe Set C to be outside some circle 
            via h(x) = (x-x0)**2 + (y-y0)**2 - r**2 >= 0."""
            return (x-ox)**2 + (y-oy)**2 - (obs_r + self.robot_r)**2

        def h_0_dot(X, U): 
            """Derivative of h_0"""
            return 2*v*((x - ox)*np.cos(th) + (y - oy)*np.sin(th))

        def h_1(X, U): 
            """h_1(x) = h_0_dot(x) + alpha_1(h_0(x)) >= 0"""
            return h_0_dot(X, U) + alpha_1*h_0(X)

        # h_2(x) = h_1_dot(x) + alpha_2(h_1(x)) >= 0
        h_1_dot = 2*v*(np.cos(th) * (1 + alpha_1*x_e + w*y_e)  +  np.sin(th) * (1 + alpha_1*y_e - w*x_e)) 
        return h_1_dot + alpha_2*h_1(X, U)

    def u_nom(self, X):
        """Nominal controller"""
        # jax.debug.print(f"X: {X} x_ref: {self.x_ref}")
        e = self.x_ref - X
        # jax.debug.print(f"current error: {e}")
        th = X[2]
        e_x, e_y, e_th = e[0], e[1], e[2]
        e_dist = jnp.hypot(e_x, e_y) 
        # jax.debug.print(f"e_dist: {e_dist}")
        # print(f"e_dist (non jax) {e_dist}, casted: {type(e_dist)}")

        def far_dist(): 
            alpha = jnp.atan2(e_y, e_x) # angle robot should be at to point towards goal 
            e_th = jnp.atan2(jnp.sin(alpha - th),  jnp.cos(alpha - th))
            return e_th
        def close_dist(): 
            return e_th

        def good_angle():
            v = self.k1 * e_dist * jnp.cos(e_th) 

            # Prevent velocity from getting too low as robot approaches goal - TODO: find a better way of doing this
            # if jnp.abs(v) < 0.3 and 0.1 < e_dist < 3: 
            #     v = 0.8 * v / self.k1
            return v
        
        def bad_angle():
            return 0.

        # if e_dist > 0.1:
        #     alpha, e_th = far_dist()
        e_th = lax.cond(e_dist > 0.1, far_dist, close_dist)
        v = lax.cond(e_th < np.pi/2, good_angle, bad_angle)

        # if e_th < np.pi/2:
        #     v = good_angle()
        # else: # dont move if not in reasonable angle
        #     v = bad_angle()
        w = self.k2 * e_th # / LOOKAHEAD_D
        # print(f"u_nom: {jnp.array([v, w])}")
        return jnp.array([v, w])


class Unicycle(CanonicalKinematics):
    def __init__(self, robot_r=DEFAULT_RR, r:float=1, w_max:float=DEFAULT_W_MAX, v_min:float=-DEFAULT_V_MAX, v_max:float=DEFAULT_V_MAX):
        """
        Args:
            r (float): wheel radius 
            w_max (float): max heading direction turn speed
        """
        super().__init__(robot_r=robot_r, v_min=v_min, v_max=v_max)
        self.kinematics_type = "unicycle"
        self.r = r
        self.w_max = w_max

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
        self.k1 = 0.3
        self.k2 = 1 

        U_nom = super().u_nom(X)
        U_nom = self.convert_control_inputs(U_nom[0], U_nom[1])
        return U_nom


class Bicycle(CanonicalKinematics):
    def __init__(self, robot_r=DEFAULT_RR, l:float=DEFAULT_L, phi_max:float=DEFAULT_PHI_MAX):
        """
        Kinematics model for Bicycle OR Ackerman system.
        Args:
            l (float): distance between axles of front/rear wheel(s)
            phi_max (float): max deflection angle of front steering wheel(s) 
                relative to robot heading direction theta
        """
        super().__init__(robot_r=robot_r)
        self.kinematics_type = "bicycle"
        self.l = l  
        self.phi_max = phi_max
        self.w_max = lambda v: 0.5*v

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
        u2 = jnp.clip(np.atan(self.l * w / v), -self.phi_max, self.phi_max)
        return jnp.array([u1, u2])

    def Xdot(self, X, U): 
        """ X' based on control input [v, phi]"""
        th = X[2]
        v, phi = U[0], U[1]
        return np.array([v*np.cos(th),
                         v*np.sin(th), 
                         v*np.tan(phi)/self.l])
   

    def u_nom(self, X):
        self.k1 = 0.3
        self.k2 = 1 

        U_nom = super().u_nom(X)
        U_nom = self.convert_control_inputs(U_nom[0], U_nom[1])
        return U_nom


# TODO: Differential drive model