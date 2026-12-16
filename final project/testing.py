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

def template_to_stencil(template, order):
    return np.linalg.inv(np.transpose(np.vander(template)))[:,-order-1]*math.factorial(order)

# A = np.array([[1, -1, 0], [-R, 0, -1], [0, -1/C, 0]])
# Ap = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1]])
# b = np.array([0, -V1, 0])

# A_full = A + Ap / dt
# state_init = np.array([0, 0, 0])
# no_derivs = np.linalg.solve(A, b)
# # print(no_derivs)

# results = [state_init]
# for i in range(100):
#     state_next = np.linalg.solve(A_full, b + Ap/dt @ results[-1])
#     results.append(state_next)
# # print(results)

# fig, ax = plt.subplots()
# results = np.array(results)
# ax.plot(results[:, 0], label='IR')
# ax.plot(results[:, 1], label='IC')
# ax.plot(results[:, 2], label='V2')
# ax.legend()


# A = np.array([[1, -1, 0], [-rL, 0, -1], [0, -1/C, 1]])
# Ap = np.array([[0, 0, 0], [-L, 0, 0], [0, 0, 1]])
# b = np.array([0, -V1, 0])
#
# A_full = A + Ap / dt
# state_init = np.array([0, 0, 0])
# results = [state_init]
# for i in range(numpoints):
#     state_next = np.linalg.solve(A_full, b + Ap/dt @ results[-1])
#     results.append(state_next)
#
# results = np.array(results)
# fig, ax = plt.subplots()
# ax.plot(results[:, 0], label='IL')
# ax.plot(results[:, 1], label='IC')
# ax.plot(results[:, 2], label='V2')
# ax.legend()
#
# A_full = A + Ap / (dt / 10)
# state_init = np.array([0, 0, 0])
# results2 = [state_init]
# for i in range(numpoints * 10):
#     state_next = np.linalg.solve(A_full, b + Ap/(dt/10) @ results2[-1])
#     results2.append(state_next)
#
# results2 = np.array(results2)
# fig, ax = plt.subplots()
# ax.plot(results2[:, 0], label='IL')
# ax.plot(results2[:, 1], label='IC')
# ax.plot(results2[:, 2], label='V2')
# ax.legend()
#
# fig, ax = plt.subplots()
# ax.plot(results[:, 0] - results2[::10, 0], label='IL error')
# ax.plot(results[:, 1] - results2[::10, 1], label='IC error')
# ax.plot(results[:, 2] - results2[::10, 2], label='V2 error')
# ax.legend()

# A = np.array([[1, 1, -1, 0], [-2*R, 0, 0, -1], [0, -2*R, 0, -1], [0, 0, -1/C, 0]])
# Ap = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]])
# b = np.array([0, -V1, -V1, 0])

# A_full = A + Ap / dt
# state_init = np.array([0, 0, 0, 0])
# results = [state_init]

# for i in range(100):
#     state_next = np.linalg.solve(A_full, b + Ap/dt @ results[-1])
#     results.append(state_next)

# results = np.array(results)
# fig, ax = plt.subplots()
# ax.plot(results[:, 0], label='IR1')
# ax.plot(results[:, 1], label='IR2')
# ax.plot(results[:, 2], label='IC')
# ax.plot(results[:, 3], label='V2')
# ax.legend()

IS = 1e-12
VT = 0.026
n = 1

# A = np.array([[1, -1, -1, 0], [-rL, 0, 0, -1], [0, 1, 0, 0],[0, 0, -1/C, 1]])
# Ap = np.array([[0, 0, 0, 0], [-L, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]])
# b = np.array([0, -V1, 0, 0])
#
# A_full = A + Ap / dt
#
# def f(x, x_prev):
#     new_b = b.copy() + Ap/dt @ x_prev + np.array([0, 0, IS*(np.exp((x[3] - V1)/VT/n) - 1), 0])
#     output = A_full @ x - new_b
#     jacobian = A_full.copy() - np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, IS/VT/n*np.exp((x[3])/VT/n)*np.exp(-V1/VT/n)], [0, 0, 0, 0]])
#     return output, jacobian
#
# state_init = np.array([0, 0, 0, 0])
# results = [state_init]
# for i in range(numpoints):
#     state_next = spo.root(lambda x: f(x, results[-1]), results[-1], jac=True).x
#     results.append(state_next)
#
# results = np.array(results)
# fig, ax = plt.subplots()
# ax.plot(results[:, 0], label='IL')
# ax.plot(results[:, 1], label='ID')
# ax.plot(results[:, 2], label='IC')
# ax.plot(results[:, 3], label='V2')
# ax.legend()

A_zero = np.array([[1, -1, -1, 0], [-rL, 0, 0, -1], [0, 1, 0, 0],[0, 0, -1/C, 1]])
A_one = np.array([[0, 0, 0, 0], [-L, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]])
boundary = np.array([0, -V1, 0, 0])
def nonlin(x):
    return np.array([0, 0, IS*(np.exp((x[3] - V1)/VT/n) - 1), 0])

def nonlin_jacobian(x):
    return np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, IS/VT/n*np.exp((x[3])/VT/n)*np.exp(-V1/VT/n)], [0, 0, 0, 0]])

def get_error_jacobi(x, x_hist, t_deltas, A, Ap, b, f_nonlin, f_nonlin_jacobi):
    stencil = template_to_stencil(np.hstack([t_deltas, 0]), 1)
    # print(stencil)
    # print(np.vstack([x_hist, x]))
    # print(stencil @ np.vstack([x_hist, x]))
    error = A @ x + Ap @ (stencil @ np.vstack([x_hist, x])) - b - f_nonlin(x)
    jacobian = A + Ap * stencil[-1] - f_nonlin_jacobi(x)
    return error, jacobian

# dt = 1e-3
# numpoints = 50
state_init = np.array([0, 0, 0, 0])
results = [state_init, state_init]
tspace = [-dt, 0]
stencil_size = 3
while tspace[-1] < dt * numpoints:
    dt_step = dt
    while True:
        result = spo.root(lambda x : get_error_jacobi(x, results[-stencil_size+1:], np.array(tspace[-stencil_size+1:]) - tspace[-1] - dt_step, A_zero, A_one, boundary, nonlin, nonlin_jacobian), results[-1], jac=True)
        state_next = result.x
        # delta_nonlin = np.abs((nonlin(state_next) - nonlin(results[-1])) / nonlin(results[-1]))
        # delta_nonlin = result.fjac / state_next[...,None]
        delta_nonlin = result.fjac @ (state_next - results[-1])

        delta_nonlin = delta_nonlin[~np.isnan(delta_nonlin)]
        # if np.all(delta_nonlin < 1/(dt_step * 60)):
        if True:
            results.append(state_next)
            tspace.append(tspace[-1] + dt_step)
            if dt != dt_step:
                print(f"{tspace[-1] + dt_step} of {dt * numpoints} ({dt_step})")
            break
        else:
            dt_step = 0.8 * dt_step

results = np.array(results)
fig, ax = plt.subplots()
ax.plot(tspace, results[:, 0], label='IL')
ax.plot(tspace, results[:, 1], label='ID')
ax.plot(tspace, results[:, 2], label='IC')
ax.plot(tspace, results[:, 3], label='V2')
ax.legend()

plt.show()