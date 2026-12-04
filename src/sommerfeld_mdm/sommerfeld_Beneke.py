import numpy as np
import mpmath as mp
from scipy.integrate import solve_ivp

def sommerfeld_solver_Beneke(M, v_rel, V_inf, V_eff, x_inf=100.0):

    V_inf = np.asarray(V_inf)
    n = V_inf.shape[0]

    I = np.eye(n, dtype=complex)

    if V_inf.shape != (n, n):
        raise ValueError("V_inf must be a square matrix.")

    if not np.allclose(V_inf, np.diag(np.diag(V_inf))):
        raise ValueError("V_inf must be diagonal.")

    if M <= 0:
        raise ValueError("M must be positive.")

    if not 0 < v_rel < 1:
        raise ValueError("v_rel must be in (0, 1).")

    # Beneke conventions
    v = v_rel / 2.0
    E = M * v**2

    # Dimensionless wave numbers
    k = np.sqrt(1.0 - np.diag(V_inf)/E + 0j)
    K = np.diag(k)

    # Initial conditions
    x0 = 1e-9

    N0 = x0 * I
    P0 = I.copy()

    y0 = np.concatenate([N0.ravel(), P0.ravel()])

    def rhs(x, y):

        N = y[:n*n].reshape(n, n)
        P = y[n*n:].reshape(n, n)

        r = x / (M*v)
        W = np.asarray(V_eff(r), dtype=complex) / E

        # Eq. (110)
        dN = I + 1j*(K @ N + N @ K) - N @ W @ N

        # Eq. (111)
        Z = -1j*K + W @ N

        # Eq. (116)
        dP = -P @ Z

        return np.concatenate([dN.ravel(), dP.ravel()])

    sol = solve_ivp(
        rhs,
        (x0, x_inf),
        y0,
        method="BDF",
        rtol=1e-10,
        atol=1e-12,
        dense_output=True
    )

    if not sol.success:
        raise RuntimeError(sol.message)



    # ============================================================
    # COULOMB MATCHING
    # ============================================================

    # Recover N and P at x_inf
    y_final = sol.y[:, -1]

    N = y_final[:n*n].reshape(n, n)
    P = y_final[n*n:].reshape(n, n)

    # Coulomb coefficients for MDM quintuplet (++--, +-, 00)
    alpha_em = 0.0338 * (1.0 - (80.379/91.1876)**2)
    C = np.array([4.0, 1.0, 0.0]) * alpha_em

    r_inf = x_inf / (M*v)

    h = np.ones(n, dtype=complex)
    ell = np.empty(n, dtype=complex)

    open_channels = E > np.diag(V_inf)

    with mp.workdps(40):

        for a in range(n):

            gap = float(E - V_inf[a, a])

            # Neutral channel: free outgoing wave
            if C[a] == 0.0:
                h[a] = np.exp(1j*k[a]*x_inf)
                ell[a] = 1j*k[a]
                continue

            if gap == 0.0:
                raise ValueError(f"Channel {a} exactly at threshold.")

            p = mp.sqrt(M*abs(gap))
            rr = mp.mpf(str(r_inf))
            cc = mp.mpf(str(C[a]))

            if gap > 0.0:

                # Open charged channel: outgoing Coulomb wave
                eta = -M*cc/(2*p)
                rho = p*rr

                def H(z):
                    return (
                        mp.coulombg(0, eta, z)
                        + 1j*mp.coulombf(0, eta, z)
                    )

                ha = H(rho)

                h[a] = complex(ha)

                # h'/h, derivative with respect to x
                ell[a] = complex(
                    (p/(M*v)) * mp.diff(H, rho) / ha
                )

            else:

                # Closed charged channel: decaying Whittaker wave
                kappa = p
                lam = M*cc/(2*kappa)
                z = 2*kappa*rr

                def H(zeta):
                    return mp.whitw(lam, mp.mpf('0.5'), zeta)

                ha = H(z)

                ell[a] = complex(
                    (2*kappa/(M*v)) * mp.diff(H, z) / ha
                )

                # h[a] is not needed for a closed incoming channel


    # Coulomb matrices
    Lc = np.diag(ell)
    Dh = np.diag(h)

    # Generalized Eq. (117)
    A = I + (1j*K - Lc) @ N

    # P @ A^(-1), without explicitly computing the inverse
    PAinv = np.linalg.solve(A.T, P.T).T

    T = np.zeros((n, n), dtype=complex)

    T[:, open_channels] = (
        PAinv[:, open_channels]
        / np.diag(Dh)[open_channels][None, :]
    )

    return T
