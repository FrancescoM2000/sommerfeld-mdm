"""Solver s-wave di Cirelli. S[:,j] corrisponde al canale incidente j."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_bvp

from sommerfeld_mdm.common import Matching, boundary_waves, energy, prepare


@dataclass( frozen=True )
class Numerical( Matching ):
    tol: float = 1.e-5
    max_nodes: int = 20000
    nodes: int = 500
    grid: str = "log"
    guess: str = "free-wave"


def sommerfeld_solver( Mchi , vrel , potential , V_inf , coulomb_coeffs=None , numerical=Numerical() ):
    """Restituisce (S,sol). Colonne chiuse nulle, maschera in sol.open_channels."""
    k, x_inf, gaps, p, C = prepare( Mchi , vrel , potential , V_inf , coulomb_coeffs , numerical )
    a, b, h = boundary_waves( Mchi , gaps , p , C , x_inf / k , numerical )
    E = energy( Mchi , vrel )
    n = len( p )
    block = n * n
    I = np.eye( n , dtype=complex )
    x_min = numerical.x_min

    if numerical.grid == "log":
        x = np.geomspace( x_min , x_inf , numerical.nodes )
    elif numerical.grid == "lin":
        x = np.linspace( x_min , x_inf , numerical.nodes )
    else:
        raise ValueError( "grid deve essere 'log' o 'lin'." )
    t = np.log( x / x_min )

    def pack( U , Q ):
        z = np.concatenate( [U.reshape( block , -1 ) , Q.reshape( block , -1 )] )
        return np.concatenate( [z.real , z.imag] )

    def unpack( w ):
        z = w[:2 * block] + 1j * w[2 * block:]
        return z.reshape( 2 , n , n , -1 )

    def rhs( t , w ):
        x = x_min * np.exp( t )
        U, Q = unpack( w )
        V = potential( x / k )
        VU = np.einsum( "ijn,jan->ian" , V , U )
        dQ = Q + x**2 * (Mchi / k**2) * (VU - E * U)
        return pack( Q , dQ )

    def boundary( wa , wb ):
        Ua, _ = unpack( wa )
        Ub, Qb = unpack( wb )
        # Q = r dU/dr, a Q - b U = 0 al bordo esterno.
        return pack( Ua[:,:,0] - I , a[:,None] * Qb[:,:,0] - b[:,None] * Ub[:,:,0] ).ravel()

    U = np.zeros( (n , n , x.size) , dtype=complex )
    if numerical.guess == "free-wave":
        iq = 1j * p[:,None] / k
        U[np.arange( n ),np.arange( n )] = np.exp( iq * (x - x_min) )
        Q = iq[:,None,:] * x * U
    elif numerical.guess == "constant":
        U[:] = I[:,:,None]
        Q = np.zeros_like( U )
    else:
        raise ValueError( "guess deve essere 'free-wave' o 'constant'." )

    sol = solve_bvp( rhs , boundary , t , pack( U , Q ) , tol=numerical.tol , max_nodes=numerical.max_nodes )
    sol.open_channels = gaps > 0
    if not sol.success:
        return None, sol

    Umax, _ = unpack( sol.y[:,-1] )
    S = np.zeros_like( I )
    mask = sol.open_channels
    S[:,mask] = Umax[mask,:,0].T / h[mask]
    return S, sol
