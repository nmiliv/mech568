# AI use statement: AI was used to convert matlab code to python.

import time
import numpy as np
import matplotlib.pyplot as plt

part_a = True
part_b = True
part_b3 = True

def lu_decomp_solve(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).flatten()
    n = A.shape[0]

    # Pivoting
    P = np.eye(n)
    for i in range(n - 1):
        row_num_small = np.argmax(np.abs(A[i:n, i]))
        row_num = i + row_num_small
        P[[i, row_num], :] = P[[row_num, i], :]

    # LU Decomposition
    U = P @ A
    L = np.eye(n)
    for i in range(n - 1):
        for j in range(i + 1, n):
            L[j, i] = U[j, i] / U[i, i]
            U[j, i:n] = U[j, i:n] - L[j, i] * U[i, i:n]

    # Forward substitution
    d = np.zeros(n)
    b_p = P @ b
    for i in range(n):
        if i == 0:
            d[i] = b_p[i]
        else:
            d[i] = b_p[i] - np.dot(L[i, :i], d[:i])

    # Backward substitution
    x = np.zeros(n)
    x[n - 1] = d[n - 1] / U[n - 1, n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]

    return x

def gauss_seidel_ig(A, b, ig, tol, max_iter):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).flatten()
    x = np.array(ig, dtype=float).flatten()
    n = len(b)

    iter_count = 0
    err = 1.0

    while iter_count < max_iter and err > tol:
        x_new = np.zeros(n)
        for i in range(n):
            term1 = np.dot(A[i, :i], x_new[:i]) if i > 0 else 0.0
            term2 = np.dot(A[i, i+1:], x[i+1:]) if i < n - 1 else 0.0
            x_new[i] = (b[i] - term1 - term2) / A[i, i]

        x = x_new
        err = np.linalg.norm(b - A @ x)
        iter_count += 1

    return x, iter_count


def mg_single_step_v(A, f, ig, n_iters):
    Nx = len(f)
    u_init = ig
    u, _ = gauss_seidel_ig(A, f, u_init, 1e-16, n_iters)

    r = f - A @ u

    # Compute Restrictor Matrix
    NC = Nx // 2
    R = np.zeros((NC, Nx))
    for i in range(NC):
        c1 = 2 * i
        c2 = 2 * i + 1
        c3 = 2 * i + 2

        R[i, c1] = 0.25
        if c2 < Nx:
            R[i, c2] = 0.5
        if c3 < Nx:
            R[i, c3] = 0.25

    # print(R)
    # Coarse grid setup
    r_course = R @ r
    A_course = 2.0 * (R @ A @ R.T)
    ig_course = np.zeros(NC)

    # Solve coarse grid
    e_course, _ = gauss_seidel_ig(A_course, r_course, ig_course, 1e-16, n_iters)

    # Update solution
    u = u + 2.0 * (R.T @ e_course)
    u, _ = gauss_seidel_ig(A, f, u, 1e-16, n_iters)

    return u

def mg_multi_step_v(A, f, ig, level, max_level, n_iters):
    Nx = len(f)
    u_init = ig
    u, _ = gauss_seidel_ig(A, f, u_init, 1e-16, n_iters)

    r = f - A @ u

    # Compute Restrictor Matrix
    NC = Nx // 2
    R = np.zeros((NC, Nx))
    for i in range(NC):
        c1 = 2 * i
        c2 = 2 * i + 1
        c3 = 2 * i + 2

        R[i, c1] = 0.25
        if c2 < Nx:
            R[i, c2] = 0.5
        if c3 < Nx:
            R[i, c3] = 0.25

    r_course = R @ r
    A_course = 2.0 * (R @ A @ R.T)

    # Recursive solve or direct solve at the max level
    if level < max_level:
        e_course = mg_multi_step_v(
            A_course, r_course, np.zeros(len(r_course)), level + 1, max_level, n_iters
        )
    else:
        e_course = np.linalg.solve(A_course, r_course)

    # Update solution
    u = u + 2.0 * (R.T @ e_course)
    u, _ = gauss_seidel_ig(A, f, u, 1e-16, n_iters)

    return u

# Parameters
L = 1.0         # Length of Bar
Nx = 1000       # Number of spatial points
K_al = 152.0    # Thermal conductivity of artery

# Discretization
dx = L / (Nx - 1)
r = K_al / (dx**2)

T = np.zeros(Nx)
F = np.zeros(Nx)

# Boundary Conditions
T_flux = 100.0
F[Nx - 1] = -r * T_flux  # Right Flux
F[0] = r * T_flux        # Left BC folding into F

# Generate coefficient matrix
KK = np.zeros((Nx, Nx))
for i in range(Nx):
    KK[i, i] = -2.0 * r
    if i < Nx - 1:
        KK[i, i + 1] = r
        KK[i + 1, i] = r

x = np.linspace(0, L, Nx)
plt.figure(figsize=(10, 6))

if part_a:
    # 1. Direct Solve (LU Decomposition)
    t_start = time.time()
    T1 = lu_decomp_solve(KK, F)
    t1 = time.time() - t_start
    print(f"Direct Solve Time: {t1:.4f} seconds")
    plt.plot(x, T1, label='Direct Solve', linewidth=2)

    # 2. Gauss-Seidel
    t_start = time.time()
    T2 = np.zeros(Nx)
    iter_max = 1000
    T2, _ = gauss_seidel_ig(KK, F, T2, 1e-4, iter_max)
    t2 = time.time() - t_start
    print(f"Gauss-Seidel Time: {t2:.4f} seconds")
    plt.plot(x, T2, label='Gauss-Seidel', linestyle='--')

    # 3. Multi-Grid One-Step V-Cycle
    t_start = time.time()
    err3 = 1.0
    T3 = np.zeros(Nx)
    n_iterations = 3
    iter_count = 1
    while err3 > 1e-4 and iter_count < iter_max:
        T3 = mg_single_step_v(KK, F, T3, n_iterations)
        err3 = np.linalg.norm(F - KK @ T3)
        iter_count += 1
    t3 = time.time() - t_start
    print(f"One-Step V-Cycle Time: {t3:.4f} seconds ({iter_count} iterations)")
    plt.plot(x, T3, label='One-Step V', linestyle='-.')

    # 4. Multi-Grid Multi-Step V-Cycle
    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 4
    n_iterations = 3
    iter_count = 1
    while err4 > 1e-4 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
    t4 = time.time() - t_start
    print(f"4-Step V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations)")
    plt.plot(x, T4, label='4-Step V', linestyle=':')

    plt.xlabel('x')
    plt.ylabel('Temperature / Solution')
    plt.title('Multi-Grid and Iterative Solvers Comparison')
    plt.legend()
    plt.grid(True)
    plt.show()

if part_b:
    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 3
    n_iterations = 3
    iter_count = 1
    while err4 > 1e-4 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
    t4 = time.time() - t_start
    print(f"3-Step V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations, {err4} error)")

    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 4
    n_iterations = 3
    iter_count = 1
    while err4 > 1e-4 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
    t4 = time.time() - t_start
    print(f"4-Step V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations, {err4} error)")

    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 5
    n_iterations = 3
    iter_count = 1
    while err4 > 1e-4 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
    t4 = time.time() - t_start
    print(f"5-Step V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations, {err4} error)")

    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 6
    n_iterations = 3
    iter_count = 1
    while err4 > 1e-4 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
    t4 = time.time() - t_start
    print(f"6-Step V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations, {err4} error)")



    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 4
    n_iterations = 1
    iter_count = 1
    while err4 > 1e-4 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
    t4 = time.time() - t_start
    print(f"4-Step, 1 iteration V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations, {err4} error)")

    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 4
    n_iterations = 2
    iter_count = 1
    while err4 > 1e-4 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
    t4 = time.time() - t_start
    print(f"4-Step, 2 iteration V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations, {err4} error)")

    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 4
    n_iterations = 3
    iter_count = 1
    while err4 > 1e-4 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
    t4 = time.time() - t_start
    print(f"4-Step, 3 iteration V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations, {err4} error)")

    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 4
    n_iterations = 4
    iter_count = 1
    while err4 > 1e-4 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
    t4 = time.time() - t_start
    print(f"4-Step, 4 iteration V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations, {err4} error)")

    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 4
    n_iterations = 5
    iter_count = 1
    while err4 > 1e-4 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
    t4 = time.time() - t_start
    print(f"4-Step, 5 iteration V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations, {err4} error)")

    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 4
    n_iterations = 6
    iter_count = 1
    while err4 > 1e-4 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
    t4 = time.time() - t_start
    print(f"4-Step, 6 iteration V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations, {err4} error)")

if part_b3:
    t_start = time.time()
    T1 = lu_decomp_solve(KK, F)
    t1 = time.time() - t_start
    print(f"Direct Solve Time: {t1:.4f} seconds")

    t_start = time.time()
    err4 = 1.0
    T4 = np.zeros(Nx)
    n_levels = 4
    n_iterations = 6
    iter_count = 1
    while err4 > 1e-10 and iter_count < 100:
        T4 = mg_multi_step_v(KK, F, T4, 1, n_levels, n_iterations)
        err4 = np.linalg.norm(F - KK @ T4)
        iter_count += 1
        print(f'iter = {iter_count}, error = {err4}, time = {time.time() - t_start}')
    t4 = time.time() - t_start
    print(f"4-Step, 6 iteration V-Cycle Time: {t4:.4f} seconds ({iter_count} iterations, {err4} error)")