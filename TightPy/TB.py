import numpy as np
import matplotlib.pyplot as plt

class Hop:
    """saut 1er voisins coutant hopEnergy selon le vecteur R, de i vers j"""
    def __init__(self, hopEnergy, r, i, j):
        self.hopEnergy=hopEnergy
        self.R=r
        self.i=i
        self.j=j
    
class Onsite:
    """reste sur le site i coutant Energy"""
    def __init__(self,Energy,i):
        self.Energy=Energy
        self.i=i

class Overlap:
    """les fonctions d'ondes se recouvre entre les site i et j séparés du vecteur R"""
    def __init__(self, scalarProduct, r, i, j):
        self.scalarProduct=scalarProduct
        self.R=r
        self.i=i
        self.j=j

class Hoppings:
    """Contient les listes de sauts possible, des sites occupé et des recouvrement"""
    def __init__(self, Hop, Onsite, Overlap,size):
        self.Hops=Hop
        self.Onsites=Onsite
        self.Overlaps=Overlap
        self.size=size

    def addHop(self,hopEnergy, r, i, j):
        newHop=Hop(hopEnergy, r, i, j)
        self.Hops.append(newHop)
        self.size=max(i, j, self.size)
    
    def addOnsite(self, Energy, i):
        newOnsite=Onsite(Energy, i)
        self.Onsites.append(newOnsite)
        self.size=max(i, self.size)
    
    def addOverlap(self, scalarProduct, r, i, j):
        newOverlap=Overlap(scalarProduct, r, i, j)
        self.append(newOverlap)
        self.size=max(i, j, self.size)


def tbHamiltonian(k, hoppings):
    size = hoppings.size
    im = 1j

    hamMatrix = np.zeros((size, size), dtype=complex)
    overlapMatrix = np.zeros((size, size), dtype=complex)

    for hop in hoppings.Hops:
        i, j = hop.i, hop.j
        phase = np.exp(im * np.dot(k, hop.R))
        hopEnergy = hop.hopEnergy * phase
        hamMatrix[i, j] += hopEnergy
        hamMatrix[j, i] += np.conj(hopEnergy)

    for site in hoppings.Onsites:
        hamMatrix[site.i, site.i] += site.Energy

    for overlap in hoppings.Overlaps:
        i, j = overlap.i, overlap.j
        phase = np.exp(im * np.dot(k, overlap.R))
        overlapMatrix[i, j] += overlap.scalarProduct * phase
        overlapMatrix[j, i] += np.conj(overlapMatrix[i, j])

    overlapMatrix += np.eye(size)

    return hamMatrix, overlapMatrix


