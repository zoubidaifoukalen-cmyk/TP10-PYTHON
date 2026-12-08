"""Lab 8 : slicing NumPy, vues et copies."""

import numpy as np


def creer_matrice():
    """Recrée la matrice M de départ (3 lignes x 4 colonnes)."""
    return np.arange(1, 13).reshape(3, 4)


# Données de départ
M = creer_matrice()
A = np.array([10, 20, 30, 40, 50])

print("M initiale :\n", M)
print("A initial  :", A)


# ---------------------------------------------------------------
# Exercice 8.1 : multiplier la dernière colonne par 10
# Objectif : modifier la matrice en place grâce au slicing.
# ---------------------------------------------------------------
print("\n=== Exercice 8.1 ===")
M[:, -1] *= 10
print("M après multiplication de la dernière colonne :\n", M)

M = creer_matrice()  # retour à l'état initial


# ---------------------------------------------------------------
# Exercice 8.2 : bloc modifié via une VUE
# Objectif : voir que modifier une vue modifie la matrice d'origine.
# ---------------------------------------------------------------
print("\n=== Exercice 8.2 ===")
bloc_vue = M[1:, :2]              # deux dernières lignes, deux premières colonnes
print("Partage la mémoire avec M :", np.shares_memory(bloc_vue, M))
bloc_vue[:] = -1
print("M après bloc -1 (via vue) :\n", M)

M = creer_matrice()  # réinitialisation


# ---------------------------------------------------------------
# Exercice 8.3 : bloc indépendant via une COPIE
# Objectif : modifier le bloc sans toucher à M.
# ---------------------------------------------------------------
print("\n=== Exercice 8.3 ===")
bloc_copy = M[1:, :2].copy()
print("Partage la mémoire avec M :", np.shares_memory(bloc_copy, M))
bloc_copy[:] = -1
print("Bloc copy modifié :\n", bloc_copy)
print("M (intacte) :\n", M)
# Comparaison : avec la vue (8.2) M change, avec la copie (8.3) M reste intacte.


# ---------------------------------------------------------------
# Exercice 8.4 : vecteur 1D, éléments intermédiaires à zéro
# Objectif : garder les extrémités, mettre le reste à 0, puis restaurer.
# ---------------------------------------------------------------
print("\n=== Exercice 8.4 ===")
A_original = A.copy()
A[1:-1] = 0
print("A modifié :", A)
A = A_original
print("A restauré :", A)


# ---------------------------------------------------------------
# Questions de cours
# ---------------------------------------------------------------
print("\n=== Questions de cours ===")

# 1. M[1, :] et M[1] : même résultat (la 2e ligne).
print("M[1, :] :", M[1, :], "| M[1] :", M[1],
      "| égaux :", np.array_equal(M[1, :], M[1]))

# 2. Modifier un slice sans .copy() modifie la matrice d'origine.
tmp = creer_matrice()
tranche = tmp[0, :2]
tranche[:] = 99
print("Après modification du slice, tmp[0] =", tmp[0])

# 3. 2e à 4e colonne : M[:, 1:4]
print("M[:, 1:4] :\n", M[:, 1:4])

# 4. Forme de M[:, 2] : vecteur 1D
print("shape de M[:, 2] :", M[:, 2].shape)        # (3,)
print("shape de M[:, 2:3] (reste 2D) :", M[:, 2:3].shape)  # (3, 1)
