import numpy as np
from scipy.spatial import Voronoi
import matplotlib.pyplot as plt

class BZ:
    """construit la 1ere Zone de Brillouin"""

    def __init__(self, RecipSpace):
        self.RecipSpace=RecipSpace
        self.hsPoint=None

    def BZ_points(self):
        """
        Calcule la BZ 2D et retourne les points de haute symétrie.
        
        b1, b2 : vecteurs du réseau réciproque (numpy arrays)
        """

        # Génère un ensemble de points autour de l'origine (réseau réciproque)
        N = 3
        pts = []
        for i in range(-N, N + 1):
            for j in range(-N, N + 1):
                pts.append(i * self.RecipSpace[0] + j * self.RecipSpace[1])
        pts = np.array(pts)

        # Construire le diagramme de Voronoi
        vor = Voronoi(pts)

        # Trouver la région contenant l’origine
        origin_index = np.argmin(np.sum(pts**2, axis=1))
        region_index = vor.point_region[origin_index]
        region = vor.regions[region_index]

        # Sommets de la BZ
        vertices = np.array([vor.vertices[i] for i in region])

        # Points de haute symétrie
        Γ = np.array([0.0, 0.0])

        # Coins (K)
        K_points = vertices

        # Milieux des arêtes (M)
        M_points = []
        nv = len(vertices)
        for i in range(nv):
            p1 = vertices[i]
            p2 = vertices[(i + 1) % nv]
            M_points.append((p1 + p2) / 2)
        M_points = np.array(M_points)
        self.hsPoint={
            "Gamma": Γ,
            "K_points": K_points,
            "M_points": M_points,
            "BZ_vertices": vertices
        }


    def plotBZ(self):
        """
        Trace la zone de Brillouin et les points Γ, K, M
        """
        Γ = self.hsPoint["Gamma"]
        K = self.hsPoint["K_points"]
        M = self.hsPoint["M_points"]
        V = self.hsPoint["BZ_vertices"]
        
        # Tracé
        plt.figure(figsize=(6,6))

        # Zone de Brillouin (polygone)
        poly = np.vstack([V, V[0]])   # boucler
        plt.plot(poly[:,0], poly[:,1], '-k', label='BZ')

        # Points Γ, K, M
        plt.scatter(Γ[0], Γ[1], color='red', label='Γ')
        plt.scatter(K[:,0], K[:,1], color='blue', label='K points')
        plt.scatter(M[:,0], M[:,1], color='green', label='M points')

        # Labels
        plt.text(Γ[0], Γ[1], " Γ", color='red', fontsize=14)

        for i,p in enumerate(K):
            plt.text(p[0], p[1], f" K{i+1}", color='blue')

        for i,p in enumerate(M):
            plt.text(p[0], p[1], f" M{i+1}", color='green')

        plt.axhline(0, color='gray', linewidth=0.5)
        plt.axvline(0, color='gray', linewidth=0.5)
        plt.gca().set_aspect('equal', 'box')

        plt.title("1ère Zone de Brillouin et points de haute symétrie")
        plt.legend()
        plt.grid(True)
        plt.show()

