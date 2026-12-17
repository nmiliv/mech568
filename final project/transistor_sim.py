import numpy as np
from matplotlib import pyplot as plt
from scipy import optimize as spo
import math

RB = 100
vt = 8.6171e-5 * 293.15
RE = 5
RC = 10
# VJC = .6
# MJC = .4
# CJC = .5e-12
# CBC = CJC / (1 - VBC / VJC)**MJC
# TFF = TF  * (1 + XTF * (if / (if + ITF) ** 2 * np.exp(VBC / 1.44 / VTF)))

# CBE = TFF * gm

CJX = 1e-12
CBC = 1e-12
CBE = 1e-12
CCS = 1e-12
VB = 5
VC = 10
VE = 0
ISC = 0
ISE = 0
IS = 1e-12
n = 1

dt = 1e-5
numpoints = 10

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
                #   Irb IcjxIcbcIbc Iec IcbeIbe Icc Irc Ire IccsIct  v2  v3  v4
A_zero = np.array([ [1,  0, -1, -1, -1, -1, -1, -1,  0,  0,  0,  0,  0,  0,  0], \
                    [0,  1,  1,  1,  1,  0,  0,  0,  1,  0, -1,  1,  0,  0,  0], \
                    [0,  0,  0,  0,  0,  1,  1,  1,  0,  1,  0, -1,  0,  0,  0], \
                    [RB, 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0], \
                    [0, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0], \
                    [0,  0, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0], \
                    [0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0], \
                    [0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0], \
                    [0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0,  0], \
                    [0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0], \
                    [0,  0,  0,  0,  0, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0], \
                    [0,  0,  0,  0,  0,  0,  0,  0,-RC,  0,  0,  0,  0,  0,  0], \
                    [0,  0,  0,  0,  0,  0,  0,  0,  0,-RE,  0,  0,  0,  0,  0], \
                    [0,  0,  0,  0,  0,  0,  0,  0,  0,  0, -1,  0,  0,  0,  0], \
                    [0,  0,  0,  0,  1,  0,  0, -1,  0,  0,  0,  1,  0,  0,  0]]) # may need BR and BF on IEC and ICC

A_one = np.zeros((15, 15))
A_one[4 , 12:15] = np.array([-CJX, 0, 0])
A_one[5 , 12:15] = np.array([CBC,-CBC, 0])
A_one[10, 12:15] = np.array([CBE, 0, -CBE])
A_one[13, 12:15] = np.array([0, CCS, 0])

boundary = np.array([0, 0, 0, -VB, -0*CJX, -0*CBC, 0, 0, 0, 0, -0*CBE, -VC, -VE, -0*CCS, 0])

def nonlin(x):
    # return np.array([0, \
    #                 0, \
    #                 0, \
    #                 0, \
    #                 0, \
    #                 0, \
    #                 -ISC * (np.exp(VBC / NC /vt) - 1), \
    #                 -BR * IS / qb * (np.exp(VBC / NR / vt) - 1), \
    #                 -ISE * (np.exp(VBE / NE / vt) - 1), \
    #                 -BF * IS / qb * (np.exp(VBE / NF / vt) - 1), \
    #                 0, \
    #                 0, \
    #                 0, \
    #                 0, \
    #                 -IS / qb  * (np.exp(VBE / NF / vt) - np.exp(VBC / NR / vt))])
    return np.array([0, \
                        0, \
                        0, \
                        0, \
                        0, \
                        0, \
                        0, \
                        -IS*(np.exp((x[12] - x[13])/vt/n) - 1), \
                        0, \
                        -IS*(np.exp((x[12] - x[14])/vt/n) - 1), \
                        0, \
                        0, \
                        0, \
                        0, \
                        0])

def nonlin_jacobian(x):
    out = np.zeros((15, 15))
    out[7, 12] = -IS/vt/n*np.exp((x[12] - x[13])/vt/n) 
    out[7, 13] =  IS/vt/n*np.exp((x[12] - x[13])/vt/n)
    out[9, 12] = -IS/vt/n*np.exp((x[12] - x[14])/vt/n)
    out[9, 14] =  IS/vt/n*np.exp((x[12] - x[14])/vt/n)
    return out

results1, tspace = run_sim([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], A_zero, A_one, boundary, nonlin, nonlin_jacobian, dt, dt * numpoints, 2)

results1 = np.array(results1)
fig, ax = plt.subplots()
ax.plot(results1[:, 0], label='IRB')
ax.plot(results1[:, 8], label='IRC')
ax.plot(results1[:, 9], label='IRE')
ax.legend()

fig, ax = plt.subplots()
ax.plot(results1[:, 12], label='V2')
ax.plot(results1[:, 13], label='V3')
ax.plot(results1[:, 14], label='V4')
ax.legend()

plt.show()