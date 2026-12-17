import numpy as np
from matplotlib import pyplot as plt
from scipy import optimize as spo
import math


R = 10
C = 1e-3
dt = 1e-5
numpoints = 5000
V1 = 5
rL = 0.001
L = 1e-3
IS = 1e-12
VT = 0.026
n = 1

def template_to_stencil(template, order):
    return np.linalg.inv(np.transpose(np.vander(template)))[:,-order-1]*math.factorial(order)

def get_error_jacobi(x, x_hist, t_deltas, A, Ap, b, f_nonlin, f_nonlin_jacobi):
    stencil = template_to_stencil(np.hstack([t_deltas, 0]), 1)
    # print(stencil)
    # print(np.vstack([x_hist, x]))
    # print(stencil @ np.vstack([x_hist, x]))
    error = A @ x + Ap @ (stencil @ np.vstack([x_hist, x])) + b + f_nonlin(x)
    jacobian = A + Ap * stencil[-1] + f_nonlin_jacobi(x)
    return error, jacobian

def run_sim(x_init, A, Ap, b, f_nonlin, f_nonlin_jacobian, delta_t, t_stop, sample_points):
    results = []
    tspace = []
    for i in range(sample_points - 1):
        results.append(x_init)
        tspace.append((-sample_points + i + 1) * delta_t)
    while tspace[-1] < t_stop:
        result = spo.root(lambda x : get_error_jacobi(x, results[-sample_points+1:], np.array(tspace[-sample_points+1:]) - tspace[-1] - delta_t, A, Ap, b, f_nonlin, f_nonlin_jacobian), results[-1], jac=True)
        state_next = result.x
        results.append(state_next)
        tspace.append(tspace[-1] + delta_t)
    return results[sample_points-2:], tspace[sample_points-2:]


A_zero = np.array([[1, -1, 0], [-R, 0, -1], [0, -1/C, 0]])
A_one = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1]])
boundary = np.array([0, V1, 0])

results, tspace = run_sim(np.array([0, 0, 0]), A_zero, A_one, boundary, lambda x : np.zeros_like(x), lambda x : np.zeros((len(x), len(x))), dt, dt * numpoints, 2)

fig, ax = plt.subplots()
results = np.array(results)
ax.set_title('RC Circuit Simulation')
ax.plot(results[:, 0], label='IR')
ax.plot(results[:, 1], label='IC')
ax.plot(results[:, 2], label='V2')
ax.legend()



A_zero = np.array([[1, 1, -1, 0], [-3*R, 0, 0, -1], [0, -3/2*R, 0, -1], [0, 0, -1/C, 0]])
A_one = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]])
boundary = np.array([0, V1, V1, 0])

results, tspace = run_sim(np.array([0, 0, 0, 0]), A_zero, A_one, boundary, lambda x : np.zeros_like(x), lambda x : np.zeros((len(x), len(x))), dt, dt * numpoints, 2)

results = np.array(results)
fig, ax = plt.subplots()
ax.set_title('RC Circuit Simulation, parallel resistors')
ax.plot(results[:, 0], label='IR1')
ax.plot(results[:, 1], label='IR2')
ax.plot(results[:, 2], label='IC')
ax.plot(results[:, 3], label='V2')
ax.legend()



A_zero = np.array([[1, -1, 0], [-rL, 0, -1], [0, -1/C, 1]])
A_one = np.array([[0, 0, 0], [-L, 0, 0], [0, 0, 1]])
boundary = np.array([0, V1, 0])

results, tspace = run_sim(np.array([0, 0, 0]), A_zero, A_one, boundary, lambda x : np.zeros_like(x), lambda x : np.zeros((len(x), len(x))), dt, dt * numpoints, 2)

results = np.array(results)
fig, ax = plt.subplots()
ax.set_title('LC Circuit Simulation')
ax.plot(results[:, 0], label='IL')
ax.plot(results[:, 1], label='IC')
ax.plot(results[:, 2], label='V2')
ax.legend()


A_zero = np.array([[1, 1, -1, 0], [R, 0, 0, 1], [0, rL, 0, 1], [0, 0, -1, 0]])
A_one = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, L, 0, 0], [0, 0, 0, C]])
boundary = np.array([0, -V1, -V1, 0])

results, tspace = run_sim(np.array([0, 0, 0, 0]), A_zero, A_one, boundary, lambda x : np.zeros_like(x), lambda x : np.zeros((len(x), len(x))), dt, dt * numpoints, 2)

results = np.array(results)
fig, ax = plt.subplots()
ax.set_title('RLC Circuit Simulation')
ax.plot(results[:, 0], label='IR')
ax.plot(results[:, 1], label='IL')
ax.plot(results[:, 2], label='IC')
ax.plot(results[:, 3], label='V2')
ax.legend()


A_zero = np.array([[1, -1, 0], [R, 0, 1], [0, 1, 0]])
A_one = np.zeros_like(A_zero)
boundary = np.array([0, -V1, 0])

def nonlin_1(x):
    return np.array([0, 0, -IS*(np.exp((x[2] - 0)/VT/n) - 1)])

def nonlin_jacobi_1(x):
    return np.array([[0, 0, 0], [0, 0, 0], [0, 0, -IS/VT/n*np.exp((x[2])/VT/n)]])

results, tspace = run_sim(np.array([0, 0, 0]), A_zero, A_one, boundary, nonlin_1, nonlin_jacobi_1, dt, dt * numpoints, 2)


results = np.array(results)
fig, ax = plt.subplots()
ax.set_title('Diode Circuit Simulation')
ax.plot(tspace, results[:, 0], label='IL')
ax.plot(tspace, results[:, 1], label='ID')
ax.plot(tspace, results[:, 2], label='V2')
ax.legend()


A_zero = np.array([[1, -1, -1, 0], [-rL, 0, 0, -1], [0, 1, 0, 0],[0, 0, -1/C, 1]])
A_one = np.array([[0, 0, 0, 0], [-L, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]])
boundary = np.array([0, V1, 0, 0])

def nonlin(x):
    return np.array([0, 0, -IS*(np.exp((x[3] - V1)/VT/n) - 1), 0])

def nonlin_jacobian(x):
    return np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, -IS/VT/n*np.exp((x[3])/VT/n)*np.exp(-V1/VT/n)], [0, 0, 0, 0]])

results, tspace = run_sim(np.array([0, 0, 0, 0]), A_zero, A_one, boundary, nonlin, nonlin_jacobian, dt, dt * numpoints, 2)


results = np.array(results)
fig, ax = plt.subplots()
ax.set_title('Diode LC Circuit Simulation')
ax.plot(tspace, results[:, 0], label='IL')
ax.plot(tspace, results[:, 1], label='ID')
ax.plot(tspace, results[:, 2], label='IC')
ax.plot(tspace, results[:, 3], label='V2')
ax.legend()

plt.show()