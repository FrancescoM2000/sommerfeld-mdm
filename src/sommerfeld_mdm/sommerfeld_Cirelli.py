import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp
import mpmath as mp
from functools import lru_cache

def Energy(Mchi,vrel):
    E = Mchi*vrel**2/4. # GeV
    return E

def k3(Mchi,vrel):
    return 0.5 * Mchi * vrel

DeltaM = 0.166
mZ = 91.1876 # GeV
mW = 80.379 # GeV
cW = mW/mZ
alpha2 = 0.0338
sw2 = 1. - cW**2
alpha_em = alpha2 * sw2
Delta = np.array([4*DeltaM, DeltaM, 0.])

# Determining the velocity at which charged channels open up
def velocity_threshold(Mchi , Delta=0.166):
    v1 = np.sqrt( 8. * Delta / Mchi )
    v2 = np.sqrt( 32. * Delta / Mchi )
    return v1 , v2

v1 , v2 = velocity_threshold(9400)

def annihilation_matrices(Mchi):

    prefactor = np.pi * alpha2**2 / (2*Mchi**2)

    # Annichilazione in WW
    Gamma_WW = prefactor * np.array([
        [4., 10., 6*np.sqrt(2)],
        [10., 25., 15*np.sqrt(2)],
        [6*np.sqrt(2), 15*np.sqrt(2), 18.]
    ])

    # Annichilazione in altri bosoni neutri
    Gamma_neutral = 2*prefactor * np.array([
        [16., 4., 0.],
        [4., 1., 0.],
        [0., 0., 0.]
    ])

    # Annichilazione in due fotoni
    Gamma_gg = sw2**2 * Gamma_neutral

    return Gamma_WW, Gamma_gg

def annihilation_cross_sections(s, Mchi):

    Gamma_WW, Gamma_gg = annihilation_matrices(Mchi)

    # Terza colonna della matrice di Sommerfeld
    s_neutral = s[:, 2]

    # Fattore per particelle iniziali identiche
    c3 = 2.

    sigma_WW = c3 * np.vdot(
        s_neutral,
        Gamma_WW @ s_neutral
    ).real

    sigma_gg = c3 * np.vdot(
        s_neutral,
        Gamma_gg @ s_neutral
    ).real

    # Conversione GeV^-2 -> cm^3/s
    conversion = 0.389379338e-27 * 2.99792458e10

    return sigma_WW*conversion, sigma_gg*conversion

def potential(r):
    V = np.zeros((3, 3, len(r)))

    V[0, 0, :] = 8*DeltaM
    V[1, 1, :] = 2*DeltaM

    return V

def potential_full(r):

    A = alpha_em/r + alpha2*cW**2*np.exp(-mZ*r)/r
    B = alpha2*np.exp(-mW*r)/r

    V = np.zeros((3, 3, len(r)))

    V[0, 0, :] = 8*DeltaM - 4*A
    V[1, 1, :] = 2*DeltaM - A

    V[0, 1, :] = V[1, 0, :] = -2*B
    V[1, 2, :] = V[2, 1, :] = -3*np.sqrt(2)*B

    return V

def momentum_matrix(Mchi, vrel, Delta):

    return np.diag(np.sqrt(Mchi * (Energy(Mchi,vrel) - 2*Delta) + 0j))



# Potenziale diagonale residuo quando i mediatori massivi sono decaduti:
# diag(8*DeltaM - 4*alpha_em/r, 2*DeltaM - alpha_em/r, 0)
COULOMB_COEFFS = np.array([4.0 * alpha_em, alpha_em, 0.0])


def potential_asymptotic(r):
    """Parte diagonale soglia + Coulomb, shape (3,3,N)."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    V = np.zeros((3, 3, len(r)))
    V[0, 0, :] = 8*DeltaM - 4*alpha_em/r
    V[1, 1, :] = 2*DeltaM - alpha_em/r
    return V


def mixing_diagnostic(rmax, Mchi=None, vrel=None):
    """Controllo LOCALE, non certificazione dell'errore osservabile.

    Residuo = V_full - V_asym.  Il massimo |V_ij|/|V^as_ii-V^as_jj|
    fornisce un indicatore del mixing nella base asintotica.
    I termini Yukawa diagonali sono riportati separatamente.
    """
    if rmax <= 0:
        raise ValueError('rmax deve essere positivo')
    V = potential_full(np.array([rmax]))[:, :, 0]
    Va = potential_asymptotic(np.array([rmax]))[:, :, 0]
    residual = V-Va
    ratios = {}
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        gap = abs(Va[i, i]-Va[j, j])
        ratios[f'{i}{j}'] = float(abs(residual[i, j])/gap) if gap > 0 else np.inf
    return {
        'rmax_mW': float(rmax*mW),
        'max_yukawa_residual_GeV': float(np.max(abs(residual))),
        'max_offdiagonal_yukawa_GeV': float(max(abs(residual[i,j]) for i,j in [(0,1),(1,2),(0,2)])),
        'max_local_mixing_ratio': float(max(ratios.values())),
        'mixing_ratios': ratios,
        'diagonal_yukawa_GeV': np.diag(residual).copy(),
    }


@lru_cache(maxsize=4096)
def _outgoing_channel_pair(Mchi, E, rmax, channel, bc_type='coulomb', mp_dps=40):
    """Ritorna (a,b,h) con condizione al bordo  a*Q - b*U = 0.

    Q=dU/dt=r*dU/dr. Le coppie a,b sono normalizzate senza
    divisioni per la funzione speciale, per evitare poli ai suoi zeri.
    h è la funzione uscente di riferimento al bordo, quando necessaria.
    """
    delta_i = float(Delta[channel])
    C = float(COULOMB_COEFFS[channel])
    gap = float(E - 2*delta_i)
    k_abs = np.sqrt(Mchi*abs(gap))

    if bc_type == 'plane' or C == 0.:
        ki = np.sqrt(Mchi*gap + 0j)
        a, b = 1.+0j, 1j*ki*rmax
        h = np.exp(1j*ki*rmax)
        return a,b,h

    if bc_type != 'coulomb':
        raise ValueError("bc_type deve essere 'plane' oppure 'coulomb'")

    # Non inventiamo una formula per il punto esatto di soglia k_i=0.
    if abs(gap) < 1.e-13:
        raise ValueError(f'Canale {channel} esattamente a soglia: usare il limite k_i -> 0 separatamente')

    with mp.workdps(mp_dps):
        rr=mp.mpf(str(rmax)); mass=mp.mpf(str(Mchi)); CC=mp.mpf(str(C))
        if gap > 0.:
            kk = mp.sqrt(mass*mp.mpf(str(gap)))
            eta = -mass*CC/(2*kk)
            rho=kk*rr
            # H_0^+ = G_0(eta,rho) + i F_0(eta,rho)
            def H(z):
                return mp.coulombg(0,eta,z)+1j*mp.coulombf(0,eta,z)
            h=H(rho)
            rhprime=rr*kk*mp.diff(H,rho)
        else:
            kap=mp.sqrt(-mass*mp.mpf(str(gap)))
            lam=mass*CC/(2*kap)
            z=2*kap*rr
            def W(zeta):
                return mp.whitw(lam,mp.mpf('0.5'),zeta)
            h=W(z)
            rhprime=rr*2*kap*mp.diff(W,z)
        scale=max(abs(h),abs(rhprime))
        if scale==0:
            raise ArithmeticError('Soluzione di riferimento con valore e derivata nulli')
        # Il rapporto h/rhprime può avere poli: qui imponiamo il Wronskiano.
        a=complex(h/scale)
        b=complex(rhprime/scale)
        # h serve solo all'estrazione delle ampiezze nei canali aperti;
        # si restituisce normalizzato al suo valore convenzionale, non per BC.
        h_out = complex(h) if gap > 0 else None
    return a,b,h_out


def boundary_channel_coefficients(Mchi,vrel,rmax,bc_type='coulomb',mp_dps=40):
    E=Energy(Mchi,vrel)
    pairs=[_outgoing_channel_pair(float(Mchi),float(E),float(rmax),i,
                                  bc_type,mp_dps) for i in range(3)]
    a=np.array([p[0] for p in pairs],dtype=complex)
    b=np.array([p[1] for p in pairs],dtype=complex)
    h=[p[2] for p in pairs]
    return a,b,h

def sommerfeld_solver_Cirelli(Mchi, vrel,
                       numerical=(1.e-5,1.e-7,None,'free-wave',20000,500,'log'),
                       bc_type='coulomb', mp_dps=40, warn_mixing=False):
    """BVP accoppiato in t=log(y/ymin), 36 componenti reali.

    Restituisce (S,sol). S[:,2] e' la colonna NEUTRA fisica necessaria
    per le cross sections. Le colonne con stato iniziale carico CHIUSO
    contengono NaN (uno stato asintotico entrante chiuso non e' fisico).
    """
    tol,ymin,ymax,guess_type,max_nodes,N,grid_type=numerical
    ndim=3; n_complex=18
    if Mchi<=0 or vrel<=0 or ymin<=0:
        raise ValueError('Mchi,vrel,ymin devono essere positivi')
    E=Energy(Mchi,vrel)
    k=k3(Mchi,vrel)
    ki=np.sqrt(Mchi*(E-2*Delta)+0j)
    q=ki/k
    if ymax is None:
        ymax=k*15./mW
    if ymax<=ymin:
        raise ValueError('ymax deve essere > ymin')
    rmax=ymax/k

    # Le BC sono calcolate UNA SOLA VOLTA e restano costanti in Newton.
    a_bc,b_bc,h_ref=boundary_channel_coefficients(Mchi,vrel,rmax,bc_type,mp_dps)
    mix=mixing_diagnostic(rmax)
    if warn_mixing and mix['max_local_mixing_ratio']>1.e-3:
        print(f"ATTENZIONE: mixing Yukawa al bordo ~{mix['max_local_mixing_ratio']:.2e}. "
              "Verificare risultati aumentando rmax.")

    if grid_type=='log':
        y_mesh=np.geomspace(ymin,ymax,N)
    elif grid_type=='lin':
        y_mesh=np.linspace(ymin,ymax,N)
    else:
        raise ValueError("grid_type deve essere 'log' o 'lin'")
    mesh=np.log(y_mesh/ymin)
    tmax=np.log(ymax/ymin)

    def to_real(z):
        return np.concatenate((z.real,z.imag),axis=0)

    def to_complex(w):
        return w[:n_complex]+1j*w[n_complex:]

    def initial_guess(t):
        y=ymin*np.exp(t)
        U=np.zeros((3,3,len(t)),dtype=complex)
        if guess_type=='free-wave':
            for i in range(3):
                U[i,i,:]=np.exp(1j*q[i]*(y-ymin))
            Q=1j*q[:,None,None]*y[None,None,:]*U
        elif guess_type=='constant':
            U[:]=np.eye(3)[:,:,None]
            Q=np.zeros_like(U)
        else:
            raise ValueError('guess_type non riconosciuto')
        return np.concatenate((U.reshape(9,-1),Q.reshape(9,-1)),axis=0)

    def ODE_real(t,w):
        Nmesh=len(t)
        y=ymin*np.exp(t)
        r=y/k
        z=to_complex(w)
        U=z[:9].reshape(3,3,Nmesh)
        Q=z[9:].reshape(3,3,Nmesh)
        V=potential_full(r)
        VU=np.einsum('ijn,jan->ian',V,U)
        A_U=(Mchi/k**2)*(VU-E*U)
        dU=Q
        dQ=Q+y[None,None,:]**2*A_U
        dz=np.concatenate((dU.reshape(9,Nmesh),dQ.reshape(9,Nmesh)),axis=0)
        return to_real(dz)

    def BC_real(wa,wb):
        za=to_complex(wa)
        zb=to_complex(wb)
        Ua=za[:9].reshape(3,3)
        Ub=zb[:9].reshape(3,3)
        Qb=zb[9:].reshape(3,3)
        bc_origin=Ua-np.eye(3)
        # a_i Q_i - b_i U_i = 0, r dU/dr = Q.
        # Evita la divisione h'/h (singolare se la funzione Coulomb/Whittaker
        # ha uno zero nel punto scelto).
        bc_infinity=a_bc[:,None]*Qb-b_bc[:,None]*Ub
        return to_real(np.concatenate((bc_origin.ravel(),bc_infinity.ravel())))

    sol=solve_bvp(ODE_real,BC_real,mesh,to_real(initial_guess(mesh)),
                  tol=tol,max_nodes=max_nodes)
    # Metadati diagnostici disponibili per tutti i punti.
    sol.matching = {'bc_type':bc_type,'rmax_GeV_inverse':rmax,
                    'rmax_over_mW':rmax*mW,'mixing':mix,
                    'a_bc':a_bc,'b_bc':b_bc}
    if not sol.success:
        print(f'WARNING: M={Mchi/1.e3:.3f} TeV v={vrel:.3e}, '
              f'nodes={len(sol.x)}, status={sol.status}: {sol.message}')
        return None,sol

    zmax=to_complex(sol.sol(tmax))
    Umax=zmax[:9].reshape(3,3)
    # R_{ia} = coefficiente del riferimento uscente h_i; s=R.T.
    # Per il canale neutro h_3 = exp(i*k*ymax/k) = exp(i*ymax).
    S=np.full((3,3),np.nan+1j*np.nan,dtype=complex)
    S[:,2]=np.exp(-1j*ymax)*Umax[2,:]
    # Canali carichi con scattering entrante FISICO solo se APERTI.
    # Qui h_ref e' H0^+ con normalizzazione standard Coulomb.
    for i in (0,1):
        if (E>2*Delta[i]) and h_ref[i] is not None:
            S[:,i]=Umax[i,:]/h_ref[i]
    return S,sol


