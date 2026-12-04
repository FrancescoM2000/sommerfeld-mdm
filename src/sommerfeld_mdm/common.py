"""Cinematica e matching s-wave. Masse in GeV, raggi in GeV^-1."""

from dataclasses import dataclass
import warnings

import mpmath as mp
import numpy as np


@dataclass( frozen=True )
class Matching:
    x_min: float = 1.e-7
    x_inf: float | None = None
    r_inf: float = 15. / 80.379  # GeV^-1, usato se x_inf è None.
    bc_type: str = "coulomb"
    mp_dps: int = 40
    mixing_tol: float | None = 1.e-3  # None disabilita l'avviso.


def energy( Mchi , vrel ):
    return Mchi * vrel**2 / 4.


def momentum( Mchi , vrel ):
    return Mchi * vrel / 2.


def prepare( Mchi , vrel , potential , V_inf , coulomb_coeffs , numerical ):
    """potential(r) accetta raggi vettoriali e restituisce (n,n,len(r))."""
    if not np.isfinite( Mchi ) or Mchi <= 0 or not 0 < vrel < 1:
        raise ValueError( "Servono Mchi > 0 e 0 < vrel < 1." )
    V_inf = np.asarray( V_inf )
    if V_inf.ndim != 2 or V_inf.shape[0] != V_inf.shape[1] or V_inf.size == 0:
        raise ValueError( "V_inf deve essere una matrice quadrata." )
    thresholds = np.diag( V_inf )
    if not np.array_equal( V_inf , np.diag( thresholds ) ) or np.iscomplexobj( thresholds ) and np.any( thresholds.imag ):
        raise ValueError( "V_inf deve essere diagonale e reale." )
    thresholds = thresholds.real
    n = len( thresholds )
    C = np.zeros( n ) if coulomb_coeffs is None else np.asarray( coulomb_coeffs , dtype=float )
    if C.shape != (n,) or not np.all( np.isfinite( C ) ) or not np.all( np.isfinite( thresholds ) ):
        raise ValueError( "Controllare soglie e coefficienti coulombiani." )
    if numerical.bc_type not in ("plane", "coulomb") or numerical.mp_dps < 2:
        raise ValueError( "Controllare bc_type e mp_dps." )

    k = momentum( Mchi , vrel )
    x_inf = numerical.x_inf if numerical.x_inf is not None else k * numerical.r_inf
    if not np.isfinite( x_inf ) or not 0 < numerical.x_min < x_inf:
        raise ValueError( "Servono 0 < x_min < x_inf finiti." )
    r_inf = x_inf / k
    V = np.asarray( potential( np.array( [r_inf] ) ) )
    if V.shape != (n, n, 1):
        raise ValueError( "potential deve restituire (n,n,len(r))." )
    if numerical.mixing_tol is not None:
        if not np.isfinite( numerical.mixing_tol ) or numerical.mixing_tol <= 0:
            raise ValueError( "mixing_tol deve essere positivo e finito." )
        asym = thresholds - C / r_inf
        i, j = np.triu_indices( n , k=1 )
        off = np.maximum( abs( V[i,j,0] ) , abs( V[j,i,0] ) )
        gap = abs( asym[i] - asym[j] )
        ratio = np.divide( off , gap , out=np.where( off > 0 , np.inf , 0. ) , where=gap > 0 )
        if np.any( ratio > numerical.mixing_tol ):
            warnings.warn( f"Mixing locale al bordo = {ratio.max():.2e}. Verificare aumentando x_inf." , RuntimeWarning , stacklevel=3 )

    gaps = energy( Mchi , vrel ) - thresholds
    p = np.sqrt( Mchi * gaps + 0j )
    return k, x_inf, gaps, p, C


def boundary_waves( Mchi , gaps , p , C , r_inf , numerical ):
    """a,b proporzionali a h,r*h'. h_ref normalizza le colonne aperte."""
    n = len( gaps )
    a = np.ones( n , dtype=complex )
    b = 1j * p * r_inf
    h_ref = np.ones( n , dtype=complex )
    with mp.workdps( numerical.mp_dps ):
        for i, gap in enumerate( gaps ):
            if C[i] == 0 or numerical.bc_type == "plane":
                if gap > 0:
                    h_ref[i] = np.exp( b[i] )
                continue
            if abs( gap ) < 1.e-13:
                raise ValueError( f"Canale coulombiano {i} a soglia entro 1e-13 GeV." )
            mass = mp.mpf( float( Mchi ) )
            charge = mp.mpf( float( C[i] ) )
            rho = mp.sqrt( mass * abs( float( gap ) ) ) * r_inf
            eta = mass * charge * r_inf / (2 * rho)
            if gap > 0:
                def wave( z ):
                    return mp.coulombg( 0 , -eta , z ) + 1j * mp.coulombf( 0 , -eta , z )
                z = rho
            else:
                def wave( z ):
                    return mp.whitw( eta , 0.5 , z )
                z = 2 * rho
            h = wave( z )
            rh_prime = z * mp.diff( wave , z )
            scale = max( abs( h ) , abs( rh_prime ) )
            a[i] = complex( h / scale )
            b[i] = complex( rh_prime / scale )
            if gap > 0:
                h_ref[i] = complex( h )
    return a, b, h_ref
