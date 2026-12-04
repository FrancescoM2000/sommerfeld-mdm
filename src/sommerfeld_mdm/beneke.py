"""Solver s-wave di Beneke. S[:,j] corrisponde al canale incidente j."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from sommerfeld_mdm.common import Matching, boundary_waves, energy, prepare


@dataclass( frozen=True )
class Numerical( Matching ):
    x_min: float = 1.e-9
    method: str = "BDF"
    rtol: float = 1.e-10
    atol: float = 1.e-12
    max_step: float = np.inf


def sommerfeld_solver( Mchi , vrel , potential , V_inf , coulomb_coeffs=None , numerical=Numerical() ):
    """Restituisce (S,sol). Colonne chiuse nulle, maschera in sol.open_channels."""
    k, x_inf, gaps, p, C = prepare( Mchi , vrel , potential , V_inf , coulomb_coeffs , numerical )
    a, b, h = boundary_waves( Mchi , gaps , p , C , x_inf / k , numerical )
    E = energy( Mchi , vrel )
    K = np.diag( p / k )
    n = len( p )
    I = np.eye( n , dtype=complex )
    x_min = numerical.x_min
    y0 = np.concatenate( [(x_min * I).ravel() , I.ravel()] )

    def rhs( x , y ):
        N, P = y.reshape( 2 , n , n )
        V = np.asarray( potential( np.array( [x / k] ) ) )[:,:,0]
        W = (V - V_inf) / E
        dN = I + 1j * (K @ N + N @ K) - N @ W @ N
        dP = -P @ (-1j * K + W @ N)
        return np.concatenate( [dN.ravel() , dP.ravel()] )

    sol = solve_ivp( rhs , (x_min , x_inf) , y0 , method=numerical.method , rtol=numerical.rtol , atol=numerical.atol , max_step=numerical.max_step , dense_output=True )
    sol.open_channels = gaps > 0
    if not sol.success:
        return None, sol

    N, P = sol.y[:,-1].reshape( 2 , n , n )
    # Matching moltiplicato per diag(a): evita di dividere per h nei canali chiusi.
    A = np.diag( a ) + np.diag( 1j * a * p / k - b / x_inf ) @ N
    matched = np.linalg.solve( A.T , P.T ).T
    S = np.zeros_like( I )
    mask = sol.open_channels
    S[:,mask] = matched[:,mask] * (a[mask] / h[mask])
    return S, sol
