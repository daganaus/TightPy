# TightPy

**TightPy** est une librairie Python pour la **modélisation tight-binding (TB) de cristaux 2D**. Elle permet de calculer les **bandes électroniques**, la **densité d’états (DOS)** via la méthode de Haydock, et de générer des **zones de Brillouin** et des structures cristallines 2D. Elle est conçue pour être **générique**, applicable à n’importe quel réseau bidimensionnel (hexagonal, carré, rectangulaire, etc.).

---

## Contenu de la librairie

### Modules principaux

#### `Crystal.py`

* **`Lattice`** : définit un réseau cristallin 2D (direct et réciproque).
* **`Cell`** : définit le motif atomique dans la cellule primitive.
* **`Crystal`** : combine réseau + motif et calcule les positions des atomes.
* **`BZ`** : calcule la **première zone de Brillouin** et les points de haute symétrie (Γ, K, M).
* **`findNeighbours`** : calcule les vecteurs de 1er et 2e voisins.

#### `TB.py`

* **`Hop`, `Onsite`, `Overlap`** : classes pour définir les sauts et recouvrements.
* **`Hoppings`** : conteneur pour tous les sauts et interactions d’un cristal.
* **`tbHamiltonian(k, hoppings)`** : construit la matrice de Hamiltonien tight-binding pour un vecteur d’onde `k`.

#### `Haydock.py`

* **`neighbours_to_index_shifts`** : convertit les vecteurs de voisins en décalages d’indices pour un cluster 2D.
* **`apply_H`** : applique le Hamiltonien TB sur un cluster réel (itération Haydock).
* **`haydock_coeffs`** : calcule les coefficients `a_n`, `b_n` de la fraction continue de Haydock.
* **`densite`** : calcule la densité d’états locale à partir des coefficients Haydock.
* **`plot_bn`** : trace l’évolution des coefficients `b_n` en fonction du nombre de récursions.
* **`graphene_DOS`** : DOS du graphène ou de tout cristal 2D bipartite.

---

## Installation

Cloner le dépôt et installer en mode développement :

```bash
git clone https://github.com/daganaus/TightPy.git
cd TightPy
pip install -e .
```

---

## Exemple d’utilisation

### Bandes 2D et 3D pour le graphène

```python
import numpy as np
from TightPy import *

# Définition du réseau et du motif
Hexa = Lattice([[3/2, -np.sqrt(3)/2], [3/2, np.sqrt(3)/2]])
GraphCell = Cell([[0,0],[1,0]], ["C","C"])
Graphene = Crystal(Hexa, GraphCell)

# Calcul des voisins
Neighbours = findNeighbours(Graphene, ordre=1)

# Hamiltonien tight-binding
hoppings = Hoppings([], [], [], size=2)
for d in Neighbours.T:
    hoppings.addHop(-2.7, d, 0, 1)

# Tracé des bandes le long du chemin de haute symétrie
bands, kpath = bands_2D(hoppings, BZ(Graphene.lattice.RecipSpace))
plotBands(bands, bands, kpath)  # comparer 1er et 2e voisins
```

### DOS via Haydock

```python
index_shifts = neighbours_to_index_shifts(Neighbours, nx=401, ny=401)
graphene_DOS(index_shifts)
```

---

## Visualisation

* `Crystal.plotCrystal()` : trace le réseau et les positions atomiques.
* `BZ.plotBZ()` : trace la première zone de Brillouin et les points Γ, K, M.
* `plotBands()` : trace les bandes électroniques analytiques et simulées.
* `plot_bn()` : visualise l’évolution des coefficients de Haydock.

---

## Fonctionnalités principales

1. Modélisation **tight-binding** générique pour tout cristal 2D.
2. Inclusion de **1er et 2e voisins** dans le Hamiltonien.
3. Génération automatique de la **zone de Brillouin** et des **points de haute symétrie**.
4. Calcul de **DOS locale** via la méthode de Haydock 
5. Visualisation des **bandes analytiques et numériques**.
6. Extensible à **d’autres structures 2D** comme TMDs (MoS₂, WS₂), silicène, h-BN, réseau carré bipartite etc...

---

## Références et inspiration

* P. R. Wallace, *The Band Theory of Graphite*, Phys. Rev. 71, 622 (1947).
* Haydock, *The recursive solution of the Schrödinger equation*, Solid State Physics 35, 215 (1980).
* Neto et al., *The electronic properties of graphene*, Rev. Mod. Phys. 81, 109 (2009).

---

