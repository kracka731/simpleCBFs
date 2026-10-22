import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import time
import pickle
from cbf_utils import *

# Unicycle dynamics using PID as nominal controller and a high order CBF to avoid static obstacle

# System parameters
state_config: dict = {
    'u_min' : -2  , # control input constraints
    'u_max' : 2   , # control input constraint
    'n_x'   : 3   , # State vector dimensions
    'n_u'   : 2   , # Control vector dimensions
    'x0'    : np.array([0,0,0.78]),     # initial state
    'x_ref' : np.array([10, 10, 0]),  # goal state
    'dynamics_type': 'unicycle'
}
env_config: dict = {
    'ox'      : 2   , # obstacle location 
    'oy'      : 5   , # obstacle location
    'robot_r' : 0.5 , # robot radius 
    'obs_r'   : 1     # static obstacle radius
}
alpha_1:float = 5 # CBF modifier
alpha_2:float = 5 # CBF modifier

ox=env_config['ox']; oy=env_config['oy']
robot_r=env_config['robot_r']; obs_r=env_config['obs_r']
x_ref = state_config['x_ref']; u_min=state_config['u_min']; u_max=state_config['u_max']

# Define system dynamics, for control affine form xdot = f(x) + g(x)*u
# angle measurements defined in radians
# X = [x \\ y \\ theta], X' = [x' \\ y' \\ theta'], U = [u \\ w]
# [x' ] = v*cos(th)
# [y' ] = v*sin(th)
# [th'] = w

# g(x), to be multiplied by control vector [v \\ w]
g:np.ndarray = lambda X: np.array([[np.cos(X[2]),0],
                                   [np.sin(X[2]),0],
                                   [0,           1]])


def h_0(X):
    """Define Safe Set C to be outside some circle 
    via h(x) = (x-x0)**2 + (y-y0)**2 - r**2 >= 0."""
    x = X[0]
    y = X[1]
    return (x-ox)**2 + (y-oy)**2 - (obs_r + robot_r)**2

def h_0_dot(X, U): 
    x, y, th = X[0], X[1], X[2]
    v, w = U[0], U[1]
    return 2*v*((x - ox)*np.cos(th) + (y - oy)*np.sin(th))

def h_1(X, U): 
    """h_1(x) = h_0_dot(x) + alpha_1(h_0(x)) >= 0"""
    return h_0_dot(X, U) + alpha_1*h_0(X)

def h_2(X, U):
    """h_2(x) = h_1_dot(x) + alpha_2(h_1(x)) >= 0"""
    x, y, th = X[0], X[1], X[2]
    v, w = U[0], U[1]
    x_e = x - x_ref[0]
    y_e = y - x_ref[1]

    h_1_dot = 2*v*(np.cos(th) * (1 + alpha_1*x_e + w*y_e)  +  np.sin(th) * (1 + alpha_1*y_e - w*x_e)) 
    return h_1_dot + alpha_2*h_1(X, U)


def u_nom(X):
    """Nominal controller"""
    e = x_ref - X
    print(f"current error: {e}")
    th = X[2]
    e_x, e_y, e_th = e[0], e[1], e[2]
    e_dist = np.hypot(e_x, e_y) 
    k1 = 0.3; k2 = 1

    if e_dist > 0.1:
        alpha = np.atan2(e_y, e_x) # angle robot should be at to point towards goal 
        e_th = np.atan2(np.sin(alpha - th),  np.cos(alpha - th))
        # print(f"th: {th}, alpha: {alpha}, e_th: {e_th}")

    if e_th < np.pi/2:
        v = k1 * e_dist * np.cos(e_th) 

        # Prevent velocity from getting too low as robot approaches goal - TODO: find a better way of doing this
        if np.abs(v) < 0.3 and 0.1 < e_dist < 3: 
            v = 0.8 * v / k1
    else: # dont move if not in reasonable angle
        v = 0 
    w = k2 * e_th 
    # print(f"u_nom: {np.array([v, w])}")
    return np.array([v, w])


