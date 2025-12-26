import numpy as np
import matplotlib.pyplot as plt
import argparse
from TightPy import *  


# ==========================================================
# PARAMÈTRES PHYSIQUES
# ==========================================================
t1 = -2.7     # 1er voisin (eV)
t2 = 0.1      # 2e voisin (eV)
e0 = 0.0      # énergie de site
L_haydock = 400   # profondeur Haydock
nx, ny = 401, 401  # taille du cluster réel (doit être impair pour avoir un centre)
# (nx,ny) choisies pour que nx//2, ny//2 soit centre
# ==========================================================
# CONSTRUCTION DU GRAPHÈNE
# ==========================================================
Hexa = Lattice([[3/2, -np.sqrt(3)/2],
                [3/2,  np.sqrt(3)/2]])

GraphCell = Cell([[0,0], [1,0]], ["C", "C"])
Graphene = Crystal(Hexa, GraphCell)

BZ_Graphene = BZ(Graphene.lattice.RecipSpace)

# construction de la cellule / réseau
Hexa = Lattice([[3/2,-np.sqrt(3)/2],[3/2,np.sqrt(3)/2]])
GraphCell = Cell([[0,0],[1,0]],["C","C"])
Graphene = Crystal(Hexa,GraphCell)
Neighbours = findNeighbours(Graphene)   # vecteurs A->B; shape attendu : (2,3) ou (3,2)

# affichage du Cristal
Graphene.plotCrystal()
BZ_Graphene = BZ(Graphene.lattice.RecipSpace)
#print(BZ_Graphene.hsPoint)
BZ_Graphene.plotBZ()
#print(Neighbours)

#######################################################################################################################



#======================
#Bandes
#======================


# +++++++++++
# Résultat Analytique
# +++++++++++

def graphene_analytic_bands(crystal, k, t1=t1, t2=t2, a=1.0):
    """
    Bandes analytiques du graphène (1er + 2e voisins)
    """
    kx, ky = k

    # 1ers voisins
    delta = findNeighbours(crystal, ordre=1)

    # 2e voisins
    A = findNeighbours(crystal, ordre=2)

    # f(k)
    f = 0
    for d in delta.T:
        f += np.exp(1j * np.dot(k, d))
    f *= t1

    # epsilon(k)
    eps=0
    for a in A.T:
        eps += np.cos(np.dot(k, a))
    eps *= 2 * t2

    Eplus = eps + np.abs(f)
    Eminus = eps - np.abs(f)

    return Eminus, Eplus



# +++++++++++
# CONSTRUCTION TB (1er + 2e voisins)
# +++++++++++
def build_tb_model(crystal, t1, t2, e0):
    nn1 = findNeighbours(crystal, ordre=1)
    nn2 = findNeighbours(crystal, ordre=2)

    nsites = len(crystal.cell)
    hoppings = Hoppings([], [], [], size=nsites)

    # on-site
    for i in range(nsites):
        hoppings.addOnsite(e0, i)

    # 1ers voisins : inter-sous-réseaux
    for d in nn1.T:
        hoppings.addHop(t1, d, 0, 1)

    # 2èmes voisins : intra-sous-réseaux
    for d in nn2.T:
        hoppings.addHop(t2, d, 0, 0)
        hoppings.addHop(t2, d, 1, 1)

    return hoppings

hoppings_nn2 = build_tb_model(Graphene, t1, t2, e0)
hoppings_nn1 = build_tb_model(Graphene, t1, 0, 0)

# +++++++++++
# BANDES 2D :
# +++++++++++
def bands_2D(hoppings, BZ, nk=100):
    Gamma = BZ.hsPoint["Gamma"]
    K = BZ.hsPoint["K_points"][0]
    M = BZ.hsPoint["M_points"][0]

    def segment(a, b, n):
        return [a + (b-a)*i/(n-1) for i in range(n)]

    kpath = segment(K, Gamma, nk)
    kpath += segment(Gamma, M, nk)[1:]
    kpath += segment(M, K, nk)[1:]

    bands = []
    for k in kpath:
        H, S = tbHamiltonian(k, hoppings)
        E = np.linalg.eigvalsh(H)
        bands.append(E)

    return np.array(bands), kpath

bands_nn1, kpath = bands_2D(hoppings_nn1, BZ_Graphene, nk=100)
bands_nn2,_ = bands_2D(hoppings_nn2, BZ_Graphene, nk=100)

# +++++++++++
# PLOT :
# +++++++++++

def plotBands(bands_nn1, bands_nn2, kpath, nk=100):
    plt.figure(figsize=(8,6))

    # --- Bandes analytiques 1er voisins ---
    E_an_min_nn1, E_an_max_nn1 = [], []
    for k in kpath:
        Emin, Emax = graphene_analytic_bands(Graphene, k, t1=t1, t2=0)
        E_an_min_nn1.append(Emin)
        E_an_max_nn1.append(Emax)
    E_an_min_nn1 = np.array(E_an_min_nn1)
    E_an_max_nn1 = np.array(E_an_max_nn1)

    plt.plot(E_an_min_nn1, 'b--', lw=2, label="Théorie 1er voisins")
    plt.plot(E_an_max_nn1, 'b--', lw=2)

    # --- Bandes analytiques 2e voisins ---
    E_an_min_nn2, E_an_max_nn2 = [], []
    for k in kpath:
        Emin, Emax = graphene_analytic_bands(Graphene, k, t1=t1, t2=t2)
        E_an_min_nn2.append(Emin)
        E_an_max_nn2.append(Emax)
    E_an_min_nn2 = np.array(E_an_min_nn2)
    E_an_max_nn2 = np.array(E_an_max_nn2)

    plt.plot(E_an_min_nn2, 'r--', lw=2, label="Théorie 2e voisins")
    plt.plot(E_an_max_nn2, 'r--', lw=2)

    step_sim = 5
    indices = np.arange(0, len(kpath), step_sim)

    # --- Bandes Simulées
    bands_nn1_decim = bands_nn1[indices]
    bands_nn2_decim = bands_nn2[indices]
    kpath_decim = [kpath[i] for i in indices]

    for i in range(bands_nn1.shape[1]):
        plt.plot(indices, bands_nn1_decim[:, i], 'o', color='black', markersize=3, linestyle='None', label='Simu 1er Voisins' if i==0 else '')
        plt.plot(indices, bands_nn2_decim[:, i], 'o', color='grey', markersize=3, linestyle='None', label='Simu 2e Voisins' if i==0 else '')
    
    # --- Ticks et labels ---
    ticks = [0, nk-1, 2*nk-2, 3*nk-3]
    labels = [r'$\Gamma$', 'K', 'M', r'$\Gamma$']
    plt.xticks(ticks, labels, fontsize=12)
    plt.ylabel("Énergie (eV)", fontsize=12)
    plt.xlabel("Points de haute symétrie", fontsize=12)
    plt.title("Bandes du graphène", fontsize=14)

    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()

# +++++++++++
# BANDES 3D : E(kx, ky)
# +++++++++++
def bands_3D(hoppings, nk=50):
    kx = np.linspace(-np.pi, np.pi, nk)
    ky = np.linspace(-np.pi, np.pi, nk)
    KX, KY = np.meshgrid(kx, ky)

    E1 = np.zeros_like(KX)
    E2 = np.zeros_like(KX)

    for i in range(nk):
        for j in range(nk):
            k = np.array([KX[i,j], KY[i,j]])
            H, _ = tbHamiltonian(k, hoppings)
            E = np.linalg.eigvalsh(H)
            E1[i,j], E2[i,j] = E

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(KX, KY, E1, alpha=0.6)
    ax.plot_surface(KX, KY, E2, alpha=0.6)

    ax.set_xlabel(r'$k_x$')
    ax.set_ylabel(r'$k_y$')
    ax.set_zlabel('Énergie (eV)')
    ax.set_title("Bandes 3D du graphène")
    plt.tight_layout()
    plt.show()



################################################################################################################################################


#+++++++++++++++++++++
#DOS : Méthode Haydock
#+++++++++++++++++++++


# conversion (approx.)
index_shifts = neighbours_to_index_shifts(Neighbours, nx, ny)
# si conversion donne moins de 1 shift, raise
if len(index_shifts) < 1:
    raise RuntimeError("Impossible de déterminer les décalages d'indices à partir de Neighbours.")


# conversion (approx.)
index_shifts = neighbours_to_index_shifts(Neighbours, nx, ny)
# si conversion donne moins de 1 shift, raise
if len(index_shifts) < 1:
    raise RuntimeError("Impossible de déterminer les décalages d'indices à partir de Neighbours.")

###################################################################################################################################################################################

#==========
#MAIN
#==============


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Graphène Tight-Binding")
    parser.add_argument('-2D', dest='do2D', action='store_true', help='Tracer les bandes le long du k-path')
    parser.add_argument('-3D', dest='do3D', action='store_true', help='Tracer les bandes sur le plan kx-ky')
    parser.add_argument('-DOS', dest='dodos', action='store_true', help='Tracer la DOS')
    args = parser.parse_args()


    if args.dodos:
        graphene_DOS(index_shifts)
    if args.do2D:
        plotBands(bands_nn1, bands_nn2, kpath)
    elif args.do3D:
        bands_3D(hoppings_nn1)
    else:
        print("Veuillez choisir -2D ou -3D ou -DOS")
