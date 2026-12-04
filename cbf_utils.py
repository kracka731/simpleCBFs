import casadi as ca
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
import time
from enum import Enum

class Lp(Enum): # Logger Params
    x_act = 'x'
    x_m = 'x_m'
    mean = 'mean'
    covar = 'covar'
    u_opt = 'u_opt'
    u_nom = 'u_nom'
    loc_error = 'loc_error'

class Barrier(Enum):
    circle = 0 
    wall = 1

def plot_goal_error(X_hist, n_x, x_ref):
    x_len = len(X_hist[:,0])

    # Set up the figure, axis, and plot element
    fig, axs = plt.subplots(n_x, 1, sharex='col')

    for i in range(n_x):
        axs[i].plot(range(x_len), [x_ref[i]]*x_len)
        axs[i].scatter(range(x_len), X_hist[:,i])
        axs[i].set(xlabel='time', ylabel=f'X[{i}]')
    fig.suptitle('Robot state and goal state over time')

    return fig, axs

def extract_mean_covar(b, n_x):
    mean = b[:n_x]
    vec_covar = b[n_x:]
    covar = jnp.diag(vec_covar)
    return mean, covar

def plot_localization_error(error:np.ndarray, n_x:int):
    x_len = len(error[:,0])

    # Set up the figure, axis, and plot element
    fig, axs = plt.subplots(n_x+1, 1, sharex='col')

    for i in range(n_x):
        axs[i].scatter(range(x_len), error[:,i])
        axs[i].set(xlabel='time', ylabel=f'X[{i}]')
    
    # then plot norm of error
    axs[-1].scatter(range(x_len), error[:,-1])
    axs[-1].set(xlabel='time', ylabel=f'Norm of error')
    fig.suptitle('Extended Kalman Filter (EKF) Localization Error')

    return fig, axs

def plot_covar_over_time(X_hist, n_x):
    x_len = len(X_hist[:,0])

    # Set up the figure, axis, and plot element
    fig, axs = plt.subplots(1, 1, sharex='col')

    for i in range(n_x):
        axs.scatter(range(x_len), np.sqrt(X_hist[:,i]), label=f'E_{i}')
    axs.set(xlabel='time', ylabel=f'sqrt of covar')
    fig.suptitle('State Estimate Covariance over Time')

    return fig, axs

def plot_nom_opt_u(U_nom_hist, U_opt_hist, n_u):
    x_len = len(U_nom_hist[:,0])

    # Set up the figure, axis, and plot element
    fig, axs = plt.subplots(n_u, 1, sharex='col')

    for i in range(n_u):
        axs[i].grid(visible=True)
        axs[i].scatter(range(x_len), U_nom_hist[:,i], label=f'u_nom')
        axs[i].scatter(range(x_len), U_opt_hist[:,i], label=f'u_opt')
        axs[i].scatter(range(x_len), abs(U_opt_hist[:,i] - U_nom_hist[:,i]), label=f'abs(difference)')
        axs[i].set(xlabel='time', ylabel=f'Control Input U[{i}]')
        axs[i].legend()
    fig.suptitle('Nominal and Optimal Control Input over Time')
    
    return fig, axs

def plot_loc(X_hist, n_x, x_ref, obs_x=None):
    x_len = len(X_hist[:,0])

    # Set up the figure, axis, and plot element
    fig, axs = plt.subplots(1, 1, sharex='col')

    axs.grid(visible=True)
    axs.plot(range(x_len), [x_ref[0]]*x_len, label=f"Goal x")
    axs.plot(range(x_len), [x_ref[1]]*x_len, label=f"Goal y")
    if not obs_x is None:
        axs.plot(range(x_len), [obs_x[0]]*x_len, label=f"Obs x")
        axs.plot(range(x_len), [obs_x[1]]*x_len, label=f"Obs y")
    axs.scatter(range(x_len), X_hist[:,0], label=f'X')
    axs.scatter(range(x_len), X_hist[:,1], label=f'Y')
    axs.set(xlabel='time', ylabel=f'2D Location (m)')
    axs.legend()
    fig.suptitle('Robot Postition over Time')
    return fig, axs
    

print_once = True
def print_control_keypoints(x_c, u_nom, u_opt, t, obs_x): 
    global print_once

    obs_dist = np.linalg.norm(x_c[:-1] - obs_x[:-1])
    if obs_dist < 2: 
        print(f"At time {t}, robot is at {x_c} with dist to obj {obs_dist}")

    w_diff = u_opt[1] - u_nom[1]
    if abs(w_diff) < 0.1 and t > 40 and print_once:
        print(f"At time {t}, robot is at {x_c} and u_opt-u_nom = {w_diff}")
        print_once = False