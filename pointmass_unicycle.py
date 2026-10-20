import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import time
import pickle
from cbf_utils import *

# ca.GlobalOptions.setNumpyMode(1)

# System parameters
state_config: dict = {
    'u_min' : -2  , # Add control input constraints
    'u_max' : 2   , # Control input constraint
    'n_x'   : 3   , # State vector dimensions
    'n_u'   : 2   , # Control vector dimensions
    'x0'    : np.array([0,0,0]),     # initial state
    'x_ref' : np.array([10, 10, 0])  # goal state
}
env_config: dict = {
    'ox'      : 3   , # obstacle location 
    'oy'      : 5   , # obstacle location
    'robot_r' : 0.5 , # robot radius 
    'obs_r'   : 1     # static obstacle radius
}
alpha_1:float = 0.7 # CBF modifier
alpha_2:float = 0.7 # CBF modifier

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
    print(f"current error: {X - x_ref}")
    x, y, th = X[0], X[1], X[2]

    k1 = 1; k2 = 3
    v = -k1 * (x*np.cos(th) + y*np.sin(th))
    w =  k2 * (np.atan2(y,x) - th + np.pi)
    U_nom = np.clip(np.array([v, w]), u_min, u_max)
    print(f"u_nom: {U_nom}")
    return U_nom


