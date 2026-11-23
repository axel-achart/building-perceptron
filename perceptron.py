"""Perceptron binaire programmé à la main avec NumPy (projet Building Perceptron).

Ce fichier contient UNE seule classe : `Perceptron`.
Elle est importée par le notebook avec `from perceptron import Perceptron`.

Rappel du modèle (Rosenblatt, 1958)
-----------------------------------
1. Somme pondérée :   z = w1*x1 + w2*x2 + ... + wn*xn + b
2. Fonction seuil :   y_pred = 1 si z >= 0, sinon 0
3. Correction :       w <- w + eta * (y - y_pred) * x
                      b <- b + eta * (y - y_pred)

Vocabulaire
-----------
- X : tableau de données, une ligne = une observation, une colonne = une variable.
- y : vraies classes (0 ou 1), une valeur par ligne de X.
- w (weights) : un poids par variable = importance de cette variable.
- b (bias) : décale la frontière de décision (comme l'ordonnée à l'origine d'une droite).
- eta (learning_rate) : taille de chaque correction.
- epoch : un passage complet sur toutes les lignes d'entraînement.

Le Perceptron ne sait tracer qu'une frontière LINÉAIRE (droite en 2D,
plan en 3D, hyperplan au-delà). Il ne converge vers zéro erreur que si
les deux classes sont séparables par une telle frontière.
"""

import numpy as np


class Perceptron:
    """Un neurone artificiel entraîné avec la règle d'apprentissage de Rosenblatt.

    Utilisation :
        model = Perceptron(learning_rate=0.01, epochs=500, random_state=42)
        model.fit(X_train, y_train)      # apprend les poids
        y_pred = model.predict(X_test)   # prédit 0 ou 1
    """

    def __init__(self, learning_rate=0.01, epochs=200, random_state=42):
        # --- Contrôle des paramètres : on refuse tout de suite une valeur absurde.
        if learning_rate <= 0:
            raise ValueError("learning_rate doit être strictement positif")
        if epochs < 1:
            raise ValueError("epochs doit être supérieur ou égal à 1")

        # Taille d'une correction. Ex. : 0.01 -> chaque poids bouge de 1 % de x.
        self.learning_rate = learning_rate
        # Nombre MAXIMAL de passages sur les données (on peut s'arrêter avant).
        self.epochs = epochs
        # Graine du hasard : même graine = même ordre de mélange = mêmes résultats.
        self.random_state = random_state

        # --- Attributs appris : ils seront remplis par fit().
        self.weights = None        # vecteur de poids, un par variable
        self.bias = 0.0            # biais (un seul nombre)
        self.errors_history = []   # nombre d'erreurs commises à chaque epoch

    @staticmethod
    def activation(z):
        """Fonction seuil (Heaviside) : transforme un score z en classe 0 ou 1.

        Exemples : activation(0.7) -> 1 ; activation(0) -> 1 ; activation(-2.3) -> 0.
        Le résultat est une décision, PAS une probabilité.
        """
        # np.where(condition, valeur_si_vrai, valeur_si_faux) fonctionne
        # aussi bien sur un seul nombre que sur un tableau de scores.
        return np.where(np.asarray(z) >= 0, 1, 0)

    def fit(self, X, y):
        """Apprend les poids et le biais à partir des exemples (X, y).

        Pour chaque ligne : on prédit, on compare à la vraie classe,
        et on corrige les poids UNIQUEMENT si la prédiction est fausse.
        Retourne self, ce qui permet d'écrire Perceptron().fit(X, y).
        """
        # Conversion en tableaux NumPy (accepte aussi un DataFrame pandas).
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        # Vérifications minimales : un message clair vaut mieux qu'un bug caché.
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X doit être un tableau 2D non vide (lignes x variables)")
        if y.ndim != 1 or len(y) != len(X) or not np.isin(y, [0, 1]).all():
            raise ValueError("y doit contenir une classe 0 ou 1 par ligne de X")
        if not np.isfinite(X).all():
            raise ValueError("X contient des NaN ou des infinis : nettoyer avant fit()")

        # Générateur aléatoire reproductible (sert uniquement à mélanger les lignes).
        rng = np.random.default_rng(self.random_state)

        # Initialisation : poids à zéro (X.shape[1] = nombre de variables).
        # Au départ z = 0 pour tout le monde, donc le modèle prédit 1 partout.
        self.weights = np.zeros(X.shape[1], dtype=float)
        self.bias = 0.0
        self.errors_history = []

        for _ in range(self.epochs):          # une itération = une epoch
            mistakes = 0                      # erreurs commises pendant cette epoch

            # rng.permutation(n) donne les indices 0..n-1 dans un ordre aléatoire :
            # on évite ainsi que l'ordre du fichier influence l'apprentissage.
            for i in rng.permutation(len(X)):
                # 1) Somme pondérée : np.dot calcule x1*w1 + ... + xn*wn.
                z = np.dot(X[i], self.weights) + self.bias
                # 2) Décision 0/1 avec la fonction seuil.
                prediction = int(self.activation(z))
                # 3) Erreur : 0 si juste, +1 si un "1" a été raté, -1 si fausse alerte.
                error = y[i] - prediction

                if error != 0:
                    # 4) Règle de Rosenblatt : w <- w + eta * erreur * x.
                    #    Exemple : eta=0.1, erreur=+1, x=[2, 1] -> w augmente de [0.2, 0.1].
                    self.weights += self.learning_rate * error * X[i]
                    # Le biais est corrigé comme un poids dont l'entrée vaudrait 1.
                    self.bias += self.learning_rate * error
                    mistakes += 1

            self.errors_history.append(mistakes)

            # Zéro erreur pendant toute une epoch : la frontière sépare parfaitement
            # les données d'entraînement, inutile de continuer.
            if mistakes == 0:
                break

        return self

    def predict(self, X):
        """Prédit la classe (0 ou 1) de chaque ligne de X avec les poids appris.

        Les poids ne sont PAS modifiés : on ne fait qu'appliquer le modèle.
        """
        if self.weights is None:
            raise RuntimeError("Le modèle n'est pas entraîné : appeler fit() avant predict()")

        X = np.asarray(X, dtype=float)
        if X.ndim == 1:                    # une seule observation -> 1 ligne
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != len(self.weights):
            raise ValueError("X n'a pas le même nombre de variables qu'à l'entraînement")
        if not np.isfinite(X).all():
            raise ValueError("X contient des NaN ou des infinis")

        # Produit matriciel : calcule z pour toutes les lignes d'un coup.
        # X (n x d) @ weights (d) -> vecteur de n scores, puis + biais.
        z = X @ self.weights + self.bias
        return self.activation(z).astype(int)
