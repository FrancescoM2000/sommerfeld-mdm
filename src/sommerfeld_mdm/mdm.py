"""Quintuplet MDM, base (++--, +-, 00). Unità naturali in GeV."""

import numpy as np

DeltaM = 0.166
mZ = 91.1876
mW = 80.379
cW = mW / mZ
sw2 = 1. - cW**2
alpha2 = 0.0338
alpha_em = alpha2 * sw2

V_inf = np.diag( [8 * DeltaM , 2 * DeltaM , 0.] )
coulomb_coeffs = alpha_em * np.array( [4. , 1. , 0.] )


def velocity_threshold( Mchi , Delta=DeltaM ):
    return np.sqrt( 8 * Delta / Mchi ) , np.sqrt( 32 * Delta / Mchi )


def potential( r ):
    """Potenziale completo. Raggio scalare -> matrice, vettore -> (3,3,N)."""
    radii = np.atleast_1d( r )
    A = (alpha_em + alpha2 * cW**2 * np.exp( -mZ * radii )) / radii
    B = alpha2 * np.exp( -mW * radii ) / radii
    V = np.zeros( (3 , 3 , radii.size) )
    V[0,0] = V_inf[0,0] - 4 * A
    V[1,1] = V_inf[1,1] - A
    V[0,1] = V[1,0] = -2 * B
    V[1,2] = V[2,1] = -3 * np.sqrt( 2 ) * B
    return V[:,:,0] if np.ndim( r ) == 0 else V


def annihilation_matrices( Mchi ):
    prefactor = np.pi * alpha2**2 / (2 * Mchi**2)
    root2 = np.sqrt( 2 )
    Gamma_WW = prefactor * np.array( [[4 , 10 , 6 * root2] , [10 , 25 , 15 * root2] , [6 * root2 , 15 * root2 , 18]] )
    Gamma_gg = 2 * prefactor * sw2**2 * np.array( [[16 , 4 , 0] , [4 , 1 , 0] , [0 , 0 , 0]] )
    return Gamma_WW, Gamma_gg


def annihilation_cross_sections( S , Mchi ):
    """(sigma*v)_WW e (sigma*v)_gamma gamma per ingresso neutro, in cm^3/s."""
    Gamma_WW, Gamma_gg = annihilation_matrices( Mchi )
    neutral = S[:,2]
    conversion = 0.389379338e-27 * 2.99792458e10
    ww = 2 * np.vdot( neutral , Gamma_WW @ neutral ).real
    gg = 2 * np.vdot( neutral , Gamma_gg @ neutral ).real
    return ww * conversion, gg * conversion
