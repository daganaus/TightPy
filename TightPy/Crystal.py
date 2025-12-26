import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi
from itertools import product

class Lattice:
    """Construit un réseau cristallin """

    def __init__(self, R):
        self.RealSpace = np.asarray(R).T
        self.RecipSpace = 2*np.pi*np.linalg.inv(self.RealSpace.T)
        self.Volume = np.linalg.det(self.RealSpace)

    def nodePos(self,str,N=3):
        positions=[]
        if str=='real':
            R = self.RealSpace
        elif str=='recip':
            R = self.RecipSpace
        for i in range(N):
            for j in range(i):
                positions.append(i*R[:,0]+j*R[:,1])
                positions.append(i*R[:,1]+j*R[:,0])
            positions.append(i*(R[:,0]+R[:,1]))
            
        return(np.array(positions))
    
    def plotNode(self,str,N):
        positions=self.nodePos(str,N)
        fig, ax = plt.subplots()
        ax.plot(positions[:,0],positions[:,1],"bo" )
        plt.show()

    def plotReal(self):
        fig, ax = plt.subplots()
        q=ax.quiver([0,0],[0,0],self.RealSpace[0,:],self.RealSpace[1,:])
        plt.show()

    def plotRecip(self):
        fig, ax = plt.subplots()
        q=ax.quiver([0,0],[0,0],self.RecipSpace[0,:],self.RecipSpace[1,:])
        plt.show()
    



class Cell:
    """Motif cristallin: positions attendues sous forme d'une liste ou array (N,dim)"""
    def __init__(self, positions, species):
        positions = np.asarray(positions)
        # normaliser la forme en (N, dim)
        if positions.ndim == 1:
            positions = positions.reshape(1, -1)
        if positions.shape[0] != len(species) and positions.shape[1] == len(species):
            positions = positions.T
        if positions.shape[0] != len(species):
            raise ValueError("positions and species must have the same length")
        self.positions = positions
        self.species = list(species)

    def __len__(self):
        return len(self.species)

    def add(self, position, symbol):
        position = np.asarray(position)
        if position.ndim == 1:
            position = position.reshape(1, -1)
        self.positions = np.vstack([self.positions, position])
        self.species.append(symbol)

class Crystal:
    """Crystal = Réseau + Motif"""
    def __init__(self, lattice, cell, order=2):
        self.lattice = lattice
        self.cell = cell
        #positions des atomes
        R = self.lattice.RealSpace.T
        pts = []
        for i in range(-order, order + 1):
            for j in range(-order, order + 1):
                for pos in self.cell.positions:
                    cart = pos + i * R[0] + j * R[1]
                    pts.append(cart)
        pts = np.array(pts).T
        self.atomPos=pts
        self.firstNeighbours=findNeighbours(self, ordre=1)
    
    def plotCrystal(self):
        fig, ax = plt.subplots()
        R = self.lattice.RealSpace.T  # vecteurs réels en lignes
        # parcourir les positions du motif
        ax.plot(self.atomPos[0, :], self.atomPos[1, :], "bo") 
        ax.plot(self.firstNeighbours[0, :], self.firstNeighbours[1, :], "ro")          
        ax.quiver([0,0],[0,0],R.T[0,:],R.T[1,:],scale_units='xy', scale=1, width=.005)          
        ax.set_aspect("equal")
        plt.show()


class BZ:
    """construit la 1ere Zone de Brillouin"""

    def __init__(self, RecipSpace):
        self.RecipSpace=RecipSpace
        self.hsPoint=self.BZ_points()

    def BZ_points(self):
        """
        Calcule la BZ 2D et retourne les points de haute symétrie.
        """

        # Génère un ensemble de points autour de l'origine (réseau réciproque)
        N = 3
        pts = []
        for i in range(-N, N + 1):
            for j in range(-N, N + 1):
                pts.append(i * self.RecipSpace[:,0] + j * self.RecipSpace[:,1])
        pts = np.array(pts)

        # Construire le diagramme de Voronoi
        vor = Voronoi(pts)

        # Trouver la région contenant l’origine
        origin_index = np.argmin(np.sum(pts**2, axis=1))
        region_index = vor.point_region[origin_index]
        region = vor.regions[region_index]

        # Sommets de la BZ
        vertices = np.array([vor.vertices[i] for i in region])
        vertices = cleanVect(vertices)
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
        M_points = cleanVect(M_points)
        return {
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

def findNeighbours(Crystal, ordre=1):
    """
    points : array 2×N contenant les positions (x, y)
    ordre  : ordre de voisinage (1 = 1ers voisins, 2 = 2èmes voisins)
    """
    # Séparer x et y
    x = Crystal.atomPos[0]
    y = Crystal.atomPos[1]

    # Distances au point (0,0)
    distances = np.sqrt(x**2 + y**2)

    # Trier et regrouper les distances uniques
    distances_uniques = np.unique(np.round(distances, 8))   # arrondi utile pour éviter les erreurs flottantes
    
    if ordre > len(distances_uniques):
        raise ValueError("Ordre demandé trop grand pour le nombre de couches de voisinage.")

    #les voisins d'ordre n sont à la distance d
    d=distances_uniques[ordre]

    # indices des points à distance d
    idx = np.where(np.abs(distances - d) < 1e-5)[0]

    # Retourne les vecteurs position dont la distance à l'origine est égale à d
    return Crystal.atomPos[:, idx]




def approx_eq(a, b, tol=1e-8):
    return np.allclose(a, b, atol=tol, rtol=0)

def dedup_floats(values, tol=1e-8):
    out = []
    for v in values:
        if not any(abs(v - x) < tol for x in out):
            out.append(v)
    return out

def cleanVect(array):
    for vect in array:
        if np.abs(vect[0])<1e-16:
            vect[0]=0
        if np.abs(vect[1])<1e-16:
            vect[1]=0   
    return array