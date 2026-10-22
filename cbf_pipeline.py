import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
import time
import pickle
from cbf_utils import *
from plot_sim import Simulation
from unicycle import env_config, state_config, h_2, u_nom, g

cbf = lambda X, U: h_2(X, U)
dt:float = 0.2 # step time

def obj(X, U):
    """Objective function to minimize"""
    return 0.5 * ca.sumsqr(U-u_nom(X))


def optimize_nlp(X, config):
    """Set up and solve an optimization problem via nplsol"""
    n_x, n_u, u_min, u_max = retrieve_state_dims_from_(config)

    # Symbolic variable for control input
    U:ca.MX = ca.MX.sym('U', n_u) 

    # Objective and constraints
    f = obj(X, U)
    lbg = [u_min] * n_u  # Lower bound 
    ubg = [u_max] * n_u  # Upper bound 

    # QP structure
    nlp:dict = {'f': f, 'x': U, 'g': ca.vertcat(-cbf(X,U), -u_min)} 
    # 'x' defines the vars being minimized over. 'f' is the function being minimized. 'g' corresponds to other constraints as functions
    opts:dict = {'ipopt.print_level':0,'print_time': 0}
    solver = ca.nlpsol('S', 'ipopt', nlp, opts)

    # Solve the NLP
    sol = solver(lbg=lbg, ubg=ubg) # can optionally give initial guess x0=[]
    u_opt = sol['x'][:].full().flatten()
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
    # opti.subject_to(opti.bounded(u_min, U[0],u_max))
    # opti.subject_to(opti.bounded(u_min, U[1],u_max))

    opts:dict = {'ipopt.print_level':0,'print_time': 0}
    opti.solver('ipopt', opts)

    sol = opti.solve()
    return sol.value(U)


def main():
    i = 0
    x1_hist = []; x2_hist = []; th_hist = []
    u1_hist = []; u2_hist = []
    x_ref = state_config['x_ref']
    x_c = state_config['x0'] # current state
    while np.linalg.norm(x_ref - x_c) > 0.1:   
        # print("-"*20) 
        i += 1 # increment of time step
        
        u_opt = optimize_optistack(x_c, state_config)
        # u_opt = u_nom(x_c) # use when testing controller w/o CBF
        # print(f"u_opt: {u_opt}")
        
        state_change = g(x_c) @ u_opt # Xdot
        # print(f"state change is {state_change*dt}/{dt}s = {state_change}/s")
        x_c = x_c + state_change*dt
        x1_hist.append(x_c[0])
        x2_hist.append(x_c[1])
        th_hist.append(x_c[2])
        u1_hist.append(u_opt[0])
        u2_hist.append(u_opt[1])
        if i>100:
            break

    # print(f"total time steps to reach goal state: {i}")
    trajectory = {
        'x': x1_hist,
        'y': x2_hist,
        'th': th_hist,
        'u1': u1_hist,
        'u2': u2_hist
    }
    with open(f'./data/cbf_static_{state_config["dynamics_type"]}_dynamics.pkl', 'wb') as file:
        pickle.dump(trajectory, file)

    X_hist = [x1_hist, x2_hist, th_hist]
    U_hist = [u1_hist, u2_hist]

    plot_error(X_hist, U_hist, state_config) 

    print(f"Now creating simulation")
    x0 = state_config['x0']
    sim = Simulation()
    sim.plot_simulation([trajectory], (x0[0], x0[1]), env_config)


if __name__ == '__main__':
    main() 