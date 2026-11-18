import casadi as ca
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
import time


def plot_goal_error(X_hist, n_x, x_ref):
    x_len = len(X_hist[:,0])

    # Set up the figure, axis, and plot element
    fig, axs = plt.subplots(n_x, 1, sharex='col')

    for i in range(n_x):
        axs[i].plot(range(x_len), [x_ref[i]]*x_len)
        axs[i].scatter(range(x_len), X_hist[:,i])
        axs[i].set(xlabel='time', ylabel=f'X[{i}]')
    fig.suptitle('Robot state and goal state over time')

    plt.show()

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

    plt.show()

def plot_covar_over_time(X_hist, n_x):
    x_len = len(X_hist[:,0])

    # Set up the figure, axis, and plot element
    fig, axs = plt.subplots(1, 1, sharex='col')

    for i in range(n_x):
        axs.scatter(range(x_len), np.sqrt(X_hist[:,i]), label=f'E_{i}')
    axs.set(xlabel='time', ylabel=f'sqrt of covar')
    fig.suptitle('State Estimate Covariance over Time')

    plt.show()
