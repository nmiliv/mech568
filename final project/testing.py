import numpy as np
from matplotlib import pyplot as plt
from scipy import optimize as spo

R = 1000
C = 1e-3
dt = 1e-5
V1 = 5
V3 = 0
L = 1e-3
rL = 0.1
numpoints = 5000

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


A = np.array([[1, -1, 0], [-rL, 0, -1], [0, -1/C, 1]])
Ap = np.array([[0, 0, 0], [-L, 0, 0], [0, 0, 1]])
b = np.array([0, -V1, 0])

A_full = A + Ap / dt
state_init = np.array([0, 0, 0])
results = [state_init]
for i in range(numpoints):
    state_next = np.linalg.solve(A_full, b + Ap/dt @ results[-1])
    results.append(state_next)

results = np.array(results)
fig, ax = plt.subplots()
ax.plot(results[:, 0], label='IL')
ax.plot(results[:, 1], label='IC')
ax.plot(results[:, 2], label='V2')
ax.legend()

A_full = A + Ap / (dt / 10)
state_init = np.array([0, 0, 0])
results2 = [state_init]
for i in range(numpoints * 10):
    state_next = np.linalg.solve(A_full, b + Ap/(dt/10) @ results2[-1])
    results2.append(state_next)

results2 = np.array(results2)
fig, ax = plt.subplots()
ax.plot(results2[:, 0], label='IL')
ax.plot(results2[:, 1], label='IC')
ax.plot(results2[:, 2], label='V2')
ax.legend()

fig, ax = plt.subplots()
ax.plot(results[:, 0] - results2[::10, 0], label='IL error')
ax.plot(results[:, 1] - results2[::10, 1], label='IC error')
ax.plot(results[:, 2] - results2[::10, 2], label='V2 error')
ax.legend()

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

A = np.array([[1, -1, -1, 0], [-rL, 0, 0, -1], [0, 1, 0, 0],[0, 0, -1/C, 1]])
Ap = np.array([[0, 0, 0, 0], [-L, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]])
b = np.array([0, -V1, 0, 0])

A_full = A + Ap / dt

def f(x, x_prev):
    new_b = b.copy() + Ap/dt @ x_prev + np.array([0, 0, IS*(np.exp((x[3] - V1)/VT/n) - 1), 0])
    output = A_full @ x - new_b
    jacobian = A_full.copy() - np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, IS/VT/n*np.exp((x[3])/VT/n)*np.exp(-V1/VT/n)], [0, 0, 0, 0]])
    return output, jacobian

state_init = np.array([0, 0, 0, 0])
results = [state_init]
for i in range(numpoints):
    state_next = spo.root(lambda x: f(x, results[-1]), results[-1], jac=True).x
    results.append(state_next)

results = np.array(results)
fig, ax = plt.subplots()
ax.plot(results[:, 0], label='IL')
ax.plot(results[:, 1], label='ID')
ax.plot(results[:, 2], label='IC')
ax.plot(results[:, 3], label='V2')
ax.legend()

plt.show()