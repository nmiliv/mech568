import numpy as np
from matplotlib import pyplot as plt
from scipy import optimize as spo
import math

R = 1000
C = 1e-3
dt = 1e-5
V1 = 5
V3 = 0
L = 1e-3
rL = 0.1
numpoints = 5000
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
    error = A @ x + Ap @ (stencil @ np.vstack([x_hist, x])) - b - f_nonlin(x)
    jacobian = A + Ap * stencil[-1] - f_nonlin_jacobi(x)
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

A_zero = np.array([[1, -1, 0], [-rL, 0, -1], [0, -1/C, 1]])
A_one = np.array([[0, 0, 0], [-L, 0, 0], [0, 0, 1]])
boundary = np.array([0, -V1, 0])
def nonlin(x): return np.zeros(3)
def nonlin_jacobian(x): return np.zeros((3, 3))

results1, tspace = run_sim([0, 0, 0], A_zero, A_one, boundary, nonlin, nonlin_jacobian, dt, dt * numpoints, 2)

results1 = np.array(results1)
fig, ax = plt.subplots()
ax.plot(results1[:, 0], label='IL')
ax.plot(results1[:, 1], label='IC')
ax.plot(results1[:, 2], label='V2')
ax.legend()

results2, tspace = run_sim([0, 0, 0], A_zero, A_one, boundary, nonlin, nonlin_jacobian, dt, dt * numpoints, 3)

results2 = np.array(results2)
fig, ax = plt.subplots()
ax.plot(results2[:, 0], label='IL')
ax.plot(results2[:, 1], label='IC')
ax.plot(results2[:, 2], label='V2')
ax.legend()

results3, tspace = run_sim([0, 0, 0], A_zero, A_one, boundary, nonlin, nonlin_jacobian, dt * 10, dt * numpoints - 10 * dt, 2)

results3 = np.array(results3)
fig, ax = plt.subplots()
ax.plot(results3[:, 0], label='IL')
ax.plot(results3[:, 1], label='IC')
ax.plot(results3[:, 2], label='V2')
ax.legend()

results4, tspace = run_sim([0, 0, 0], A_zero, A_one, boundary, nonlin, nonlin_jacobian, dt * 10, dt * numpoints - 10 * dt, 3)

results4 = np.array(results4)
fig, ax = plt.subplots()
ax.plot(results4[:, 0], label='IL')
ax.plot(results4[:, 1], label='IC')
ax.plot(results4[:, 2], label='V2')
ax.legend()


fig, ax = plt.subplots()
ax.set_title("finer, 2 and 3")
ax.plot(results1[:, 0] - results2[:, 0], label='IL')
ax.plot(results1[:, 1] - results2[:, 1], label='IC')
ax.plot(results1[:, 2] - results2[:, 2], label='V2')
ax.legend()

fig, ax = plt.subplots()
ax.set_title("coarser, 2 and 3")
ax.plot(results3[:, 0] - results4[:, 0], label='IL')
ax.plot(results3[:, 1] - results4[:, 1], label='IC')
ax.plot(results3[:, 2] - results4[:, 2], label='V2')
ax.legend()

fig, ax = plt.subplots()
ax.set_title("2 points")
ax.plot(results1[::10, 0] - results3[:, 0], label='IL')
ax.plot(results1[::10, 1] - results3[:, 1], label='IC')
ax.plot(results1[::10, 2] - results3[:, 2], label='V2')
ax.legend()

fig, ax = plt.subplots()
ax.set_title("3 points")
ax.plot(results2[::10, 0] - results4[:, 0], label='IL')
ax.plot(results2[::10, 1] - results4[:, 1], label='IC')
ax.plot(results2[::10, 2] - results4[:, 2], label='V2')
ax.legend()

fig, ax = plt.subplots()
ax.set_title("fine 2 minus coarse 3")
ax.plot(results1[::10, 0] - results4[:, 0], label='IL')
ax.plot(results1[::10, 1] - results4[:, 1], label='IC')
ax.plot(results1[::10, 2] - results4[:, 2], label='V2')
ax.legend()

plt.show()