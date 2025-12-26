import numpy as np
import matplotlib.pyplot as plt

t1 = -2.7       # hopping

e0 = 0.0       # site energy
L_haydock = 400   # profondeur Haydock
nx, ny = 401, 401  # taille du cluster réel (doit être impair pour avoir un centre)
# (nx,ny) choisies pour que nx//2, ny//2 soit centre



def neighbours_to_index_shifts(Neighbours, nx, ny):
    # convertir les vecteurs réels en décalages d'indices exacts
    # scale = distance entre sites A et B sur la grille
    arr = np.array(Neighbours).T   # shape (N,2)
    # plus petit vecteur non nul
    norms = np.linalg.norm(arr, axis=1)
    scale = norms.min()  # distance réelle la plus petite -> 1 unité de grille

    shifts = []
    for d in arr:
        # division par scale pour convertir en indices de grille
        idx = np.round(d / scale).astype(int)
        shifts.append(tuple(idx))
    # unique
    shifts_unique = list(dict.fromkeys(shifts))
    return shifts_unique

def apply_H(psi, index_shifts, t=t1):
    """
    Applique H|psi> sur le cluster (periodic boundary).
    psi: array shape (2, nx, ny) with psi[0]=A-sublattice, psi[1]=B-sublattice
    index_shifts: list of (dx,dy) integer displacements from A->B
    renvoie array (2, nx, ny)
    """
    psiA = psi[0]
    psiB = psi[1]
    newA = np.zeros_like(psiA, dtype=complex)
    newB = np.zeros_like(psiB, dtype=complex)

    # A <- sum_{delta} t * B(r+delta)
    for (dx,dy) in index_shifts:
        # np.roll: positive dx shifts array down/right; treat as periodic
        newA += t * np.roll(np.roll(psiB, shift=dx, axis=0), shift=dy, axis=1)
        # B <- sum_{delta} t * A(r-delta)
        newB += t * np.roll(np.roll(psiA, shift=-dx, axis=0), shift=-dy, axis=1)

    # plus éventuel terme on-site e0
    # but here e0 is zero (graphène bipartite), include for generality
    newA += e0 * psiA
    newB += e0 * psiB

    return np.array([newA, newB])

def haydock_coeffs(index_shifts, L=L_haydock, t=t1, nx=nx, ny=ny):
    """
    Génère coefficients a_n et b_n par la procédure de Lanczos/Haydock
    en 2D sur cluster nx x ny pour le graphène (psi initial localisé sur A centre).
    """
    psi_minus = np.zeros((2, nx, ny), dtype=complex)
    psi_plus  = np.zeros((2, nx, ny), dtype=complex)

    # état initial localisé sur un site A au centre
    psi_minus[0, nx//2, ny//2] = 1.0 + 0j

    lista = np.zeros(L+1, dtype=float)
    listb = np.zeros(L+1, dtype=float)

    a = 0.0 + 0j
    b = 0.0

    for n in range(L):
        Hpsi = apply_H(psi_minus, index_shifts, t)

        # a_n = <psi_minus | Hpsi >
        a_complex = np.vdot(psi_minus.flatten(), Hpsi.flatten())  # conj(psi_minus) · Hpsi
        a = a_complex.real  # on s'attend à réel (hermitian)
        lista[n] = a

        # construction du vecteur non-orthogonal
        psi_temp = Hpsi - a * psi_minus - b * psi_plus

        # norme pour b_{n+1}
        bnew_sq = np.vdot(psi_temp.flatten(), psi_temp.flatten()).real
        b = np.sqrt(max(bnew_sq, 0.0))
        listb[n+1] = b

        if b < 1e-16:
            # vecteur nul -> on stoppe la procédure (spectre fini)
            # on remplit les restes par des zéros
            lista[n+1:] = 0.0
            listb[n+2:] = 0.0
            break

        # normalisation
        psi_temp /= b

        # shift pour itération suivante
        psi_plus, psi_minus = psi_minus, psi_temp

    # calcul des coefficients asymptotiques ainf, binf (moyenne des derniers)
    tail = 10
    if L < tail + 1:
        tail = max(1, L//5)
    ainf = float(np.mean(lista[max(0, L-tail):L]))
    binf = float(np.mean(listb[max(0, L-tail):L]))

    # stocker dernier terminator aussi
    lista[L] = ainf
    listb[L] = binf
    print(listb)
    return lista, listb, ainf, binf


def densite(E, lista, listb, ainf, binf, L):
    """
    E peut être scalaire (float) ; on retourne densité scalaire.
    Utilise exactement le terminator analytique et la fraction continue.
    """
    # forcer E en complexe pour la suite
    E_c = complex(E)

    # terminator G_infty (on choisit la branche qui donne une Im(G)<=0 pour E réel)
    disc = (E_c - ainf)**2 - 4*binf**2
    # sqrt branch: use complex sqrt so that when inside band disc<0, sqrt gives imag
    sqrt_disc = np.lib.scimath.sqrt(disc)
    # résoudre la quadratique : b^2 G^2 - (E-a) G + 1 = 0
    # solutions: (E-a ± sqrt((E-a)^2 - 4 b^2)) / (2 b^2)
    # on choisit le signe qui donne Im(G) < 0 (convention G(E + i0^+))
    G_inf_plus = (E_c - ainf + sqrt_disc) / (2 * binf**2)
    G_inf_minus = (E_c - ainf - sqrt_disc) / (2 * binf**2)
    # choisir la branche correcte (imaginaire négative)
    G = G_inf_minus if G_inf_minus.imag < 0 else G_inf_plus

    # fraction continue (descendre)
    for i in range(L, 0, -1):
        denom = (E_c - lista[i]) - (listb[i]**2) * G
        G = 1.0 / denom

    # densité d'état locale
    rho = - (2.0 / np.pi) * G.imag
    # parfois arrondir au positif
    return abs(rho)

def plot_bn(listb, binf, L):
    n = np.arange(1, L+1)

    plt.figure(figsize=(7,5))
    plt.plot(n, listb[1:L+1], label=r"$b_n$", lw=1.8)
    plt.axhline(binf, color='r', linestyle='--', label=r"$b_\infty$")
    plt.xlabel("Ordre de récursion n")
    plt.ylabel(r"Coefficient $b_n$ (eV)")
    plt.title("Évolution des coefficients $b_n$ (méthode de Haydock)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def graphene_DOS(index_shifts, t=t1, L=L_haydock):
    lista, listb, ainf, binf = haydock_coeffs(index_shifts, L=L, t=t, nx=nx, ny=ny)

    #Convergence de b_n
    plot_bn(listb, binf, L)


    # window d'énergie centrée sur ainf
    Emin = ainf - 3*binf
    Emax = ainf + 3*binf
    E = np.linspace(Emin, Emax, 1200)
    dos_vals = np.array([densite(e, lista, listb, ainf, binf, L) for e in E])
    plt.figure(figsize=(7,5))
    plt.plot(E, dos_vals, lw=1.8)
    plt.title("DOS locale du graphène (Haydock 2D)")
    plt.xlabel("Énergie (eV)")
    plt.ylabel("Densité d'état (états/(eV.site))")
    plt.grid(True)
    plt.show()
