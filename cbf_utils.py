import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import time
import pickle 


def plot_error(X_hist, U_hist, n_x, x_ref):
    x_len = len(X_hist[0])

    # Set up the figure, axis, and plot element
    fig, axs = plt.subplots(n_x, 1, sharex='col')

    for i in range(n_x):
        axs[i].plot(range(x_len), [x_ref[i]]*x_len)
        axs[i].scatter(range(x_len), X_hist[i])
        axs[i].set(xlabel='time', ylabel=f'X[{i}]')

    plt.show()