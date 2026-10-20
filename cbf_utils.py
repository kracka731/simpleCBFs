import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import time
import pickle 



def retrieve_state_dims_from_(config):
    n_x = config['n_x']
    n_u = config['n_u']
    u_min = config['u_min']
    u_max = config['u_max']
    return n_x, n_u, u_min, u_max


def plot_error(X_hist, U_hist, config):
    n_x, n_u, _, _ = retrieve_state_dims_from_(config)
    x_ref = config['x_ref']

    n_plots = n_x + n_u
    x_len = len(X_hist[0])
    # rows = n_plots/2

    # Set up the figure, axis, and plot element
    fig, axs = plt.subplots(n_plots, 1, figsize=(6,5), sharex='col')
    # axs.set_xlim(-5, 15)
    # axs.set_ylim(-3, 12)
    # axs.set_aspect('equal')
    # axs.grid()

    for i in range(n_x):
        axs[i].plot(range(x_len), [x_ref[i]]*x_len)
        axs[i].scatter(range(x_len), X_hist[i])
        axs[i].set(xlabel='time', ylabel=f'X[{i}]')

    plt.show()