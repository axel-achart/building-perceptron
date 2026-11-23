# Guide complet du projet — Building Perceptron

> Ce document permet à une personne qui découvre le projet de l'installer, de l'exécuter et de comprendre **chaque étape**, de la donnée brute jusqu'aux conclusions. Commandes prévues pour **Windows** (PowerShell).

## Sommaire

1. [Objectif du projet](#1-objectif-du-projet)
2. [Exigences du sujet et où elles sont traitées](#2-exigences-du-sujet-et-où-elles-sont-traitées)
3. [Arborescence et rôle de chaque fichier](#3-arborescence-et-rôle-de-chaque-fichier)
4. [Installation sous Windows](#4-installation-sous-windows)
5. [Exécuter le notebook](#5-exécuter-le-notebook)
6. [La classe `Perceptron`](#6-la-classe-perceptron)
7. [Circulation des données](#7-circulation-des-données)
8. [Chaque étape de traitement](#8-chaque-étape-de-traitement)
9. [Les visualisations](#9-les-visualisations)
10. [Les choix mathématiques](#10-les-choix-mathématiques)
11. [Entraînement et prédictions](#11-entraînement-et-prédictions)
12. [Les métriques](#12-les-métriques)
13. [Résultats et conclusions](#13-résultats-et-conclusions)
14. [Problèmes courants et solutions](#14-problèmes-courants-et-solutions)
15. [Limites connues du livrable](#15-limites-connues-du-livrable)

---

## 1. Objectif du projet

**Building Perceptron** est un projet du Bachelor IA de La Plateforme, réalisé par **Axel, Romain et Dehlia**. Il a trois buts :

1. **Comprendre** le Machine Learning, le Deep Learning et le fonctionnement d'un neurone artificiel (le Perceptron).
2. **Programmer** notre propre Perceptron en Python orienté objet, sans utiliser de modèle tout fait.
3. **Appliquer** ce Perceptron au dataset **Breast Cancer Wisconsin (Diagnostic)** pour classer des tumeurs du sein en **bénignes (B)** ou **malignes (M)**, puis évaluer et discuter les résultats.

> Projet pédagogique : le modèle ne doit jamais servir à un diagnostic médical.

---

## 2. Exigences du sujet et où elles sont traitées

| Exigence | Où la trouver |
|---|---|
| Différences ML / DL, comparaison | `notebook.ipynb` Partie 1 (§ 1.1 à 1.3) ; diapositive 4 |
| Trois applications du Deep Learning | `notebook.ipynb` § 1.4 ; diapositive 4 |
| Questions théoriques sur le Perceptron (définition, lien biologique, fonction mathématique, apprentissage, activation, entraînement, limites) + schéma | `notebook.ipynb` Partie 2 (Q1 à Q7 + schéma) ; diapositive 5 |
| Classe Perceptron en POO, codée par nous | `perceptron.py` ; `notebook.ipynb` Partie 3 ; diapositive 12 |
| Test sur données aléatoires | `notebook.ipynb` § 3.1 à 3.4 (2D, 5D, AND, XOR) |
| Chargement du dataset Wisconsin | `notebook.ipynb` Partie 4 ; diapositive 6 |
| Traitement et nettoyage | `notebook.ipynb` § 4.3 et Partie 5 ; diapositive 7 |
| Analyse exploratoire (EDA) | `notebook.ipynb` Partie 6 ; diapositives 8 à 10 |
| Préparation, standardisation, sans fuite | `notebook.ipynb` Partie 7 ; diapositive 11 |
| Réduction de dimension (PCA) | `notebook.ipynb` Partie 8 ; diapositive 11 |
| Entraînement de notre Perceptron | `notebook.ipynb` Partie 9 ; diapositive 12 |
| Évaluation : accuracy, précision, rappel, F1, matrice de confusion | `notebook.ipynb` Partie 10 ; diapositive 13 |
| Interprétation des résultats et des erreurs | `notebook.ipynb` § 10.3 ; diapositive 13 |
| Limites et pistes d'amélioration (sans implémentation) | `notebook.ipynb` Partie 11 ; diapositive 14 |

---

## 3. Arborescence et rôle de chaque fichier

```text
building-perceptron/
├── perceptron.py                   # La classe Perceptron (notre modèle), commentée ligne par ligne
├── notebook.ipynb                  # LE document principal : théorie + code + graphiques + résultats
├── requirements.txt                # Bibliothèques Python nécessaires
├── README.md                       # Présentation rapide du dépôt
├── GUIDE_COMPLET_PROJET.md         # Ce guide : fonctionnement de A à Z
├── GUIDE_SOUTENANCE_COMPLET.md     # Scripts et préparation de l'oral (Axel, Romain, Dehlia)
├── .gitignore                      # Fichiers à ne pas versionner (.venv, caches…)
├── data/
│   └── raw/
│       ├── bcw_data.csv            # Dataset original (569 lignes × 33 colonnes)
│       └── bcw_description.txt     # Description officielle des colonnes (UCI)
├── figures/                        # 13 graphiques PNG générés automatiquement par le notebook
└── presentation/
    ├── Building Perceptron (1).pdf     # Présentation de départ du groupe (copie non modifiée)
    └── Building_Perceptron_FINAL.pptx  # Présentation finale, 15 diapositives + notes de présentateur
```

| Fichier | Rôle | Modifier ? |
|---|---|---|
| `perceptron.py` | Définit `Perceptron` : `__init__`, `activation`, `fit`, `predict`. Importé par le notebook. | Oui, pour changer le modèle |
| `notebook.ipynb` | Exécute tout le projet dans l'ordre, avec explications avant et après chaque bloc. | Oui |
| `data/raw/*` | Données brutes. **Ne jamais modifier** : tout nettoyage se fait dans le notebook. | Non |
| `figures/*.png` | Régénérées à chaque exécution du notebook ; utilisées dans le PowerPoint. | Automatique |
| `presentation/*.pptx` | Diapositives de soutenance ; notes privées dans le volet Notes. | Oui, dans PowerPoint |

---

## 4. Installation sous Windows

### 4.1 Installer Python

1. Télécharger **Python 3.10 ou plus récent** (le projet a été testé avec **Python 3.12.8**) sur <https://www.python.org/downloads/windows/>.
2. Pendant l'installation, cocher **« Add python.exe to PATH »**.
3. Vérifier dans PowerShell :

```powershell
py --version
```

### 4.2 Configurer VS Code

1. Installer **Visual Studio Code** : <https://code.visualstudio.com/>.
2. Installer les extensions **Python** et **Jupyter** (éditeur : Microsoft).
3. **Fichier → Ouvrir le dossier…** → choisir le dossier `building-perceptron` (la racine, celle qui contient `notebook.ipynb`).

### 4.3 Créer l'environnement virtuel

Un **environnement virtuel** (`.venv`) est un dossier qui contient une installation Python propre au projet : les bibliothèques installées pour ce projet n'interfèrent pas avec les autres.

Dans le terminal de VS Code (**Terminal → Nouveau terminal**), à la racine du projet :

```powershell
py -m venv .venv
```

Activer l'environnement (facultatif, mais pratique) :

```powershell
.venv\Scripts\Activate.ps1
```

> Si PowerShell refuse l'activation (« l'exécution de scripts est désactivée »), ce n'est pas bloquant : utilisez directement `.venv\Scripts\python.exe` comme dans les commandes ci-dessous. Vous pouvez aussi autoriser les scripts pour votre utilisateur avec `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### 4.4 Installer les bibliothèques

```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

| Bibliothèque | Utilisation dans le projet |
|---|---|
| `numpy` | Calculs vectoriels du Perceptron (produit scalaire, mises à jour des poids) |
| `pandas` | Lecture du CSV, nettoyage, statistiques descriptives |
| `matplotlib` | Tous les graphiques |
| `scikit-learn` | Séparation train/test, standardisation, PCA, métriques (**pas** le modèle) |
| `notebook`, `ipykernel` | Exécuter le notebook (navigateur ou VS Code) |

---

## 5. Exécuter le notebook

### Option A — dans VS Code (recommandé)

1. Ouvrir `notebook.ipynb`.
2. En haut à droite, **Sélectionner le noyau** → **Python Environments** → `.venv`.
3. Cliquer sur **Redémarrer** puis **Exécuter tout** (*Restart* puis *Run All*).
4. Lire les explications Markdown et les résultats sous chaque cellule. L'exécution complète prend quelques secondes.

### Option B — dans le navigateur (Jupyter)

```powershell
.venv\Scripts\python.exe -m notebook
```

Une page s'ouvre dans le navigateur : ouvrir `notebook.ipynb`, puis **Kernel → Restart Kernel and Run All Cells**.

### Option C — exécution en ligne de commande (vérification)

```powershell
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Cette commande exécute toutes les cellules depuis un noyau neuf et enregistre les résultats dans le fichier : c'est la meilleure preuve que le notebook fonctionne de haut en bas.

> **Important :** le notebook doit être lancé depuis la **racine du projet**, car il lit `data/raw/bcw_data.csv` et importe `perceptron.py` avec des chemins relatifs.

---

## 6. La classe `Perceptron`

Fichier : `perceptron.py`. Utilisation :

```python
from perceptron import Perceptron

model = Perceptron(learning_rate=0.01, epochs=500, random_state=42)
model.fit(X_train, y_train)        # apprend les poids
y_pred = model.predict(X_test)     # prédit 0 ou 1
```

| Élément | Rôle | Détail |
|---|---|---|
| `__init__(learning_rate, epochs, random_state)` | Constructeur | Vérifie et stocke les réglages ; prépare `weights = None`, `bias = 0.0`, `errors_history = []` |
| `activation(z)` | Fonction seuil | `np.where(z >= 0, 1, 0)` : 1 si le score est positif ou nul, sinon 0 |
| `fit(X, y)` | Apprentissage | Vérifie les données, initialise les poids à 0, puis pour chaque epoch mélange les lignes, prédit chaque ligne et corrige les poids en cas d'erreur ; s'arrête si une epoch se termine sans erreur |
| `predict(X)` | Prédiction | Calcule `z = X @ weights + bias` pour toutes les lignes et applique le seuil ; ne modifie pas les poids |
| `weights` | Attribut appris | Un poids par variable d'entrée |
| `bias` | Attribut appris | Décale la frontière de décision |
| `errors_history` | Suivi | Nombre d'erreurs à chaque epoch (courbe d'apprentissage) |

**Boucle d'apprentissage, pas à pas (une ligne `x` de vraie classe `y`) :**

1. `z = np.dot(x, weights) + bias` → somme pondérée.
2. `prediction = activation(z)` → 0 ou 1.
3. `error = y - prediction` → 0 (juste), +1 (un 1 raté), −1 (fausse alerte).
4. Si `error != 0` : `weights += learning_rate * error * x` et `bias += learning_rate * error`.

**Exemple :** `x = [2, 1]`, `y = 1`, prédiction `0`, `learning_rate = 0.1` → erreur `+1` → les poids augmentent de `[0.2, 0.1]` et le biais de `0.1`.

Les vérifications (`ValueError`, `RuntimeError`) donnent un message clair si l'on oublie `fit()`, si `X` contient des valeurs manquantes ou si le nombre de variables est incohérent.

---

## 7. Circulation des données

```text
data/raw/bcw_data.csv  (569 × 33)
        │  pd.read_csv
        ▼
df_raw ──► contrôle qualité (types, manquants, doublons, id, cible)
        │  suppression de Unnamed: 32 et id ; encodage B=0 / M=1
        ▼
X (569 × 30)  +  y (569)
        │  EDA : classes, distributions, échelles, boxplots, outliers, corrélations
        │  train_test_split(test_size=0.20, stratify=y, random_state=42)
        ▼
X_train (455 × 30)                    X_test (114 × 30)
        │ StandardScaler.fit_transform        │ .transform (paramètres du train)
        ▼                                     ▼
X_train_scaled                        X_test_scaled
        │ PCA(0.95).fit_transform             │ .transform (axes du train)
        ▼                                     ▼
X_train_pca (455 × 10)                X_test_pca (114 × 10)
        │ Perceptron.fit                      │ Perceptron.predict
        ▼                                     ▼
model (10 poids + 1 biais)  ─────────►  y_pred  ──► métriques, matrice de confusion
```

**Règle d'or : tout ce qui est « appris » (moyennes, écarts-types, axes PCA, poids) l'est uniquement sur le train.** Le test ne subit que des `transform` et `predict`. C'est ce qui évite la **fuite de données**.

---

## 8. Chaque étape de traitement

| # | Étape | Code clé | Pourquoi | Résultat |
|---|---|---|---|---|
| 1 | Chargement | `pd.read_csv("data/raw/bcw_data.csv")` | Lire les données | 569 × 33 |
| 2 | Contrôle qualité | `dtypes`, `isna().sum()`, `duplicated()`, `nunique()` | Connaître les problèmes avant d'agir | 569 NaN tous dans `Unnamed: 32` ; 0 doublon ; `id` unique |
| 3 | Nettoyage | `drop(columns=empty_columns)`, `drop(columns=["id"])` | Colonne vide inutile ; identifiant sans sens médical | 569 × 30 |
| 4 | Encodage | `map({"B": 0, "M": 1})` | Le modèle calcule avec des nombres ; M = classe à détecter | 357 zéros, 212 uns |
| 5 | EDA | histogrammes, boxplots, IQR, corrélations | Justifier les décisions suivantes | voir § 9 |
| 6 | Séparation | `train_test_split(..., stratify=y)` | Évaluer sur des données jamais vues | 455 / 114 |
| 7 | Standardisation | `StandardScaler` | Mettre toutes les variables à la même échelle | moyenne 0, écart-type 1 sur le train |
| 8 | PCA | `PCA(n_components=0.95)` | Résumer 30 variables redondantes | 10 composantes, 95,21 % |
| 9 | Entraînement | `Perceptron(...).fit(...)` | Apprendre les poids | 500 epochs, 97,80 % sur le train |
| 10 | Prédiction et évaluation | `predict`, `confusion_matrix`, métriques | Mesurer la généralisation | 97,37 % d'accuracy |

**Choix volontairement non faits :** pas d'imputation (aucune valeur manquante dans les mesures), pas de suppression d'outliers (valeurs réelles et informatives), pas de réglage des hyperparamètres sur le test.

---

## 9. Les visualisations

Toutes les figures sont enregistrées dans `figures/` à chaque exécution.

| Fichier | Ce qu'il montre | Message principal |
|---|---|---|
| `01_schema_perceptron.png` | Schéma entrées → poids → somme → seuil → sortie | Fonctionnement d'un neurone |
| `02_frontiere_donnees_aleatoires.png` | Points aléatoires et frontière apprise | Notre classe retrouve la vraie droite |
| `03_repartition_classes.png` | 357 B / 212 M | Déséquilibre modéré → rappel + stratify |
| `04_echelles_variables.png` | Moyennes des variables, échelle log | Échelles × 13 000 → standardiser |
| `05_distributions_par_classe.png` | Histogrammes B vs M | Taille et concavité discriminent |
| `06_boxplots_B_M.png` | Boxplots B vs M | Malins plus gros et plus irréguliers |
| `07_outliers_iqr.png` | Nombre d'outliers par variable | Surtout `_se` et taille ; conservés |
| `08_correlations.png` | Matrice de corrélation (10 variables `_mean`) | Forte redondance → PCA |
| `09_correlation_cible.png` | Corrélation de chaque variable avec le diagnostic | Concavité et taille les plus liées |
| `10_pca_variance.png` | Variance cumulée selon le nombre de composantes | 10 composantes = 95,21 % |
| `11_pca_2d.png` | Tumeurs dans le plan PC1 / PC2 | Classes presque linéairement séparables |
| `12_apprentissage.png` | Erreurs par epoch | Pas de convergence (≈ 15 erreurs) |
| `13_matrice_confusion.png` | TN 71, FP 1, FN 2, TP 40 | 2 cancers manqués |

---

## 10. Les choix mathématiques

| Choix | Formule | Justification |
|---|---|---|
| Somme pondérée | $z = \sum_i w_i x_i + b$ | Définition du Perceptron |
| Activation seuil | $\hat{y} = 1$ si $z \ge 0$, sinon 0 | Classification binaire |
| Règle de Rosenblatt | $w \leftarrow w + \eta (y-\hat{y}) x$, $b \leftarrow b + \eta (y-\hat{y})$ | Corrige uniquement les erreurs |
| Standardisation | $x' = (x - \mu_{train}) / \sigma_{train}$ | Échelles × 13 000 ; PCA sensible à l'échelle |
| Règle de Tukey (outliers) | $x < Q1 - 1{,}5\,IQR$ ou $x > Q3 + 1{,}5\,IQR$ | Repérage standard des valeurs atypiques |
| Corrélation de Pearson | $r = \mathrm{cov}(a,b) / (\sigma_a \sigma_b)$ | Mesurer la redondance linéaire |
| PCA à 95 % | plus petit $k$ tel que $\sum_{j \le k} \text{variance}_j \ge 95\%$ | Seuil classique, non arbitraire |
| Classe positive M = 1 | — | Le rappel mesure les cancers détectés |

---

## 11. Entraînement et prédictions

- **Hyperparamètres :** `learning_rate=0.01`, `epochs=500`, `random_state=42`.
- **Entrée :** `X_train_pca` (455 × 10) et `y_train`.
- **Déroulement observé :** 27 erreurs à la 1ʳᵉ epoch, puis ≈ 15 par epoch jusqu'à la 500ᵉ : le modèle **ne converge pas**, car les classes se chevauchent légèrement (données non parfaitement linéairement séparables).
- **Poids finaux :** 10 poids + 1 biais ; accuracy sur le train : **97,80 %**.
- **Prédiction :** `model.predict(X_test_pca)` → un vecteur de 114 valeurs 0/1.
- **Remarque :** avec des poids initialisés à 0, changer `learning_rate` multiplie tous les poids et le biais par le même facteur : les prédictions sont identiques.

**Modifier le modèle :** changer les paramètres dans la cellule de la Partie 9, puis relancer **tout** le notebook (Restart + Run All). Ne jamais choisir les paramètres en regardant les résultats du test.

---

## 12. Les métriques

Classe positive : **M = 1**.

| Métrique | Formule | Valeur | Lecture |
|---|---|---|---|
| Accuracy | (TP + TN) / total | **97,37 %** (111/114) | Part de bonnes réponses |
| Précision (M) | TP / (TP + FP) | **97,56 %** (40/41) | Quand le modèle dit « malin », il a raison |
| Rappel (M) | TP / (TP + FN) | **95,24 %** (40/42) | Part des cancers détectés |
| F1 (M) | 2PR / (P + R) | **96,39 %** | Compromis précision / rappel |
| Spécificité (B) | TN / (TN + FP) | **98,61 %** (71/72) | Part des bénins reconnus |

**Matrice de confusion :** TN = 71, FP = 1, FN = 2, TP = 40. **Référence naïve** (toujours « bénin ») : 63,16 % d'accuracy, 0 % de rappel.

---

## 13. Résultats et conclusions

- Le Perceptron codé à la main obtient **97,37 % d'accuracy** et **95,24 % de rappel** sur 114 tumeurs jamais vues.
- Les erreurs (2 FN, 1 FP) sont des **cas limites** : score $|z| \approx 0{,}07$ contre 0,65 en moyenne pour les bonnes réponses.
- **Limites :** frontière linéaire ; pas de convergence ; pas de probabilité ; une seule séparation train/test ; PCA moins interprétable ; 2 cancers manqués.
- **Pistes (non implémentées, comme demandé) :** validation croisée stratifiée, algorithme pocket, régression logistique avec seuil ajusté, SVM / MLP, validation externe.

---

## 14. Problèmes courants et solutions

| Problème | Cause probable | Solution |
|---|---|---|
| `py` ou `python` introuvable | Python absent du PATH | Réinstaller Python en cochant « Add python.exe to PATH » |
| `Activate.ps1 ne peut pas être chargé` | Politique d'exécution PowerShell | Utiliser `.venv\Scripts\python.exe` directement, ou `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `ModuleNotFoundError: No module named 'sklearn'` (ou pandas…) | Mauvais noyau / dépendances non installées | Sélectionner le noyau `.venv` dans VS Code ; relancer `pip install -r requirements.txt` |
| `ModuleNotFoundError: No module named 'perceptron'` | Notebook lancé depuis un autre dossier | Ouvrir le dossier racine dans VS Code ; garder `perceptron.py` à côté du notebook |
| `FileNotFoundError: CSV introuvable` | Mauvais dossier de travail ou CSV déplacé | Lancer depuis la racine ; vérifier `data/raw/bcw_data.csv` |
| VS Code ne propose pas `.venv` comme noyau | Environnement créé après l'ouverture de VS Code | **Ctrl+Maj+P** → « Python: Select Interpreter » → `.venv` ; recharger la fenêtre |
| Résultats différents de ceux du guide | Cellules exécutées dans le désordre | **Restart** puis **Run All** |
| Les modifications de `perceptron.py` ne sont pas prises en compte | Module déjà importé dans le noyau | Redémarrer le noyau |
| `TypeError: boxplot() got an unexpected keyword argument 'tick_labels'` | Matplotlib < 3.9 | `pip install -U "matplotlib>=3.9"` |
| Les notes du PowerPoint n'apparaissent pas | Volet Notes masqué | **Affichage → Notes**, ou **Diaporama → Mode Présentateur** |

---

## 15. Limites connues du livrable

- Le **sujet officiel PDF** « Building Perceptron » n'est pas présent dans le dépôt (le PDF du dossier `presentation/` est la présentation de départ du groupe). Les exigences listées au § 2 ont été reconstituées à partir de la structure du notebook d'origine et de cette présentation.
- La répartition des diapositives 1-5 (Axel) et 11-14 (Dehlia) est une **hypothèse** : à ajuster si besoin dans les notes du PowerPoint.
- Les résultats reposent sur **une seule séparation** train/test (`random_state=42`).
