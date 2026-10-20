import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import time
import pickle
from cbf_utils import *
from pointmass_unicycle import env_config, state_config, h_2, u_nom, g

cbf = lambda X, U: h_2(X, U)
dt:float = 0.1  # Sampling time
N:int = 10     # Horizon

def obj(X, U):
    """Objective function to minimize"""
    # return 0.5 * abs(U-u_nom(X))**2
    return 0.5 * ca.sumsqr(U-u_nom(X))


def optimize_nlp(X, config):
    """Set up and solve an optimization problem via nplsol"""
    n_x, n_u, u_min, u_max = retrieve_state_dims_from_(config)

    # Symbolic variables
    U:ca.MX = ca.MX.sym('U', n_u) # each column is a different timestep
    # X = ca.MX.sym('X', n_x)  

    # Objective and constraints
    f = obj(X, U)
    # f = ca.Function('f', [X,U], [f], ['X','U'],['U_ideal'])

    # Control input bounds
    lbg = [u_min] * n_u  # Lower bound 
    ubg = [u_max] * n_u  # Upper bound 

    # QP structure
    nlp:dict = {'f': f, 'x': U, 'g': ca.vertcat(-cbf(X,U), -u_min)} 
    # 'x' defines the vars being minimized over. 'f' is the function being minimized. 'g' corresponds to other constraints as functions
    opts:dict = {'ipopt.print_level':0,'print_time': 0}
    solver = ca.nlpsol('S', 'ipopt', nlp, opts)

    # Solve the NLP
    sol = solver(lbg=lbg, ubg=ubg) # can optionally give initial guess x0=[]
    # x_opt = sol['x'][:n_x].full().flatten()
    u_opt = sol['x'][:].full().flatten()
    # total_cost += sol['f']
    return u_opt


def optimize_optistack(X, config):
    """Set up and solve an optimization problem via Opti Stack"""
    n_x, n_u, u_min, u_max = retrieve_state_dims_from_(config)
    opti = ca.Opti()

    x = opti.parameter(n_x)
    opti.set_value(x, X)

    U = opti.variable(n_u)

    opti.minimize(obj(X, U))
    opti.subject_to(cbf(X,U) >= 0)
    opti.subject_to(opti.bounded(u_min, U[0],u_max))
    opti.subject_to(opti.bounded(u_min, U[1],u_max))

    opts:dict = {'ipopt.print_level':0,'print_time': 0}
    opti.solver('ipopt', opts)

    sol = opti.solve()
    return sol.value(U)


def main():
    # Continue evaluating while positional error is greater than 0.1
    i = 0
    x1_hist = []; x2_hist = []; x3_hist = []
    ux_hist = []; uy_hist = []
    x_ref = state_config['x_ref']
    x_c = state_config['x0'] # current state
    while np.linalg.norm(x_ref - x_c) > 0.1:    
        i += 1 # increment of time step
        
        u_opt = optimize_nlp(x_c, state_config)
        # print(f"sol: {u_opt}")
        
        state_change = g(x_c) @ u_opt # Xdot
        x_c = x_c + state_change*dt
        # print(f"current state: {x_c}")
        x1_hist.append(x_c[0])
        x2_hist.append(x_c[1])
        x3_hist.append(x_c[2])
        ux_hist.append(u_opt[0])
        uy_hist.append(u_opt[1])
        if i>20:
            break

    print(f"total time steps to reach goal state: {i}")
    trajectory = {
        'x': x1_hist,
        'y': x2_hist,
        'dx': x3_hist,
        'ux': ux_hist,
        'uy': uy_hist
    }
    with open(f'./data/mpc_cbf_static_N_10_gamma_{0.7}.pkl', 'wb') as file:
        pickle.dump(trajectory, file)

    plot_error([x1_hist, x2_hist, x3_hist], [ux_hist, uy_hist], state_config) 


if __name__ == '__main__':
    main() 