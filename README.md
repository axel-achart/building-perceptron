# Building Perceptron

Projet du Bachelor IA de **La Plateforme**, réalisé par **Axel, Romain et Dehlia**.

Nous avons **programmé nous-mêmes un Perceptron** (un neurone artificiel) en Python orienté objet, puis nous l'avons appliqué au dataset **Breast Cancer Wisconsin (Diagnostic)** pour classer des tumeurs du sein en **bénignes** ou **malignes**.

> ⚠️ Projet pédagogique : le modèle ne doit jamais servir à poser un diagnostic médical.

## Résultats en bref

| Élément | Valeur |
|---|---|
| Données | 569 tumeurs, 30 variables numériques, 357 bénignes / 212 malignes |
| Séparation | 455 tumeurs d'entraînement / 114 de test (stratifiée, `random_state=42`) |
| Préparation | Standardisation + PCA : 30 variables → **10 composantes (95,21 % de variance)** |
| Modèle | Notre classe `Perceptron` (`learning_rate=0.01`, `epochs=500`) |
| **Accuracy (test)** | **97,37 %** |
| Précision / Rappel / F1 (classe maligne) | 97,56 % / **95,24 %** / 96,39 % |
| Matrice de confusion | TN = 71 · FP = 1 · FN = 2 · TP = 40 |
| Référence naïve « toujours bénin » | 63,16 % d'accuracy, 0 % de rappel |

## Contenu du dépôt

```text
building-perceptron/
├── perceptron.py                   # Notre classe Perceptron (commentée ligne par ligne)
├── notebook.ipynb                  # Document principal : théorie, code, graphiques, résultats
├── requirements.txt                # Dépendances Python
├── GUIDE_COMPLET_PROJET.md         # Fonctionnement complet du projet, de A à Z
├── GUIDE_SOUTENANCE_COMPLET.md     # Scripts et préparation de l'oral des trois intervenants
├── data/raw/
│   ├── bcw_data.csv                # Dataset original (UCI)
│   └── bcw_description.txt         # Description des colonnes
├── figures/                        # Graphiques générés par le notebook
└── presentation/
    ├── Building Perceptron (1).pdf     # Présentation de départ (non modifiée)
    └── Building_Perceptron_FINAL.pptx  # Présentation finale avec notes de présentateur
```

## Démarrage rapide (Windows, PowerShell)

À la racine du projet :

```powershell
py -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Puis, au choix :
- **VS Code** : ouvrir `notebook.ipynb`, sélectionner le noyau `.venv`, puis **Restart** et **Run All** ;
- **navigateur** :

```powershell
.venv\Scripts\python.exe -m notebook
```

Tout le notebook s'exécute en quelques secondes. Le guide détaillé (installation de Python, VS Code, problèmes courants) se trouve dans [GUIDE_COMPLET_PROJET.md](GUIDE_COMPLET_PROJET.md).

## Ce que fait le notebook

1. **Veille** : Machine Learning vs Deep Learning, trois applications du Deep Learning.
2. **Perceptron** : les 7 questions théoriques (définition, lien biologique, formule, apprentissage, activation, entraînement, limites) et un schéma.
3. **Notre classe** : tests sur données aléatoires (2D et 5D), fonction AND (réussie) et XOR (échec attendu).
4. **Dataset** : chargement et contrôle qualité (types, valeurs manquantes, doublons, `id`).
5. **Nettoyage** : suppression de la colonne vide `Unnamed: 32` et de `id`, encodage `B = 0`, `M = 1`.
6. **Analyse exploratoire** : classes, échelles, distributions, boxplots, outliers (IQR), corrélations.
7. **Préparation sans fuite** : séparation train/test stratifiée, standardisation apprise sur le train.
8. **PCA** : 10 composantes conservent 95,21 % de la variance.
9. **Entraînement** de notre Perceptron et courbe d'apprentissage.
10. **Évaluation** : accuracy, précision, rappel, F1, spécificité, matrice de confusion, analyse des erreurs.
11. **Conclusion** : limites et pistes d'amélioration (proposées, non implémentées).

## Utiliser notre classe

```python
from perceptron import Perceptron

model = Perceptron(learning_rate=0.01, epochs=500, random_state=42)
model.fit(X_train, y_train)       # X : tableau (lignes × variables), y : 0 ou 1
y_pred = model.predict(X_test)    # prédictions 0 ou 1
print(model.weights, model.bias, model.errors_history[:5])
```

## Présentation et soutenance

`presentation/Building_Perceptron_FINAL.pptx` contient 14 diapositives de contenu + une diapositive de remerciements. **Chaque diapositive a ses notes de présentateur** (intervenant, script oral, explications techniques, questions possibles avec réponses, références au code), visibles dans **Affichage → Notes** ou en **Mode Présentateur** (`Alt + F5`), jamais à l'écran du public.

| Diapositives | Intervenant |
|---|---|
| 1 – 5 : projet, veille, Perceptron | Axel |
| 6 – 10 : dataset, nettoyage, analyse exploratoire | Romain |
| 11 – 14 : PCA, modélisation, évaluation, conclusion | Dehlia |

## Données

**Breast Cancer Wisconsin (Diagnostic)** — UCI Machine Learning Repository (Wolberg, Street, Mangasarian, 1995). Chaque ligne décrit les noyaux cellulaires d'une image de ponction à l'aiguille fine : 10 mesures (rayon, texture, périmètre, surface, régularité, compacité, concavité, points concaves, symétrie, dimension fractale) × 3 statistiques (`_mean`, `_se`, `_worst`).

## Sources

- Rosenblatt, F. (1958). *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*. Psychological Review, 65(6).
- Minsky, M. & Papert, S. (1969). *Perceptrons*. MIT Press.
- [UCI — Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- [scikit-learn — PCA](https://scikit-learn.org/stable/modules/decomposition.html#pca) · [Métriques de classification](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
- [IBM — AI vs Machine Learning vs Deep Learning](https://www.ibm.com/think/topics/ai-vs-machine-learning-vs-deep-learning-vs-neural-networks)
- [Google — Quick, Draw!](https://quickdraw.withgoogle.com/)
