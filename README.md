*English version*

# Building Perceptron


## Project's context

This project was done at La Plateforme as an introduction to Deep Learning. The idea is to go back to the very first artificial neuron, the **perceptron** invented by Frank Rosenblatt in 1958, and to build it ourselves instead of using a ready-made library.

The project has three steps:
1. A short research on Machine Learning and Deep Learning, and on how a perceptron works (math function, learning rule, activation function, training process, limits).
2. Coding our own `Perceptron` class in Python (object-oriented) and testing it on random data.
3. Using this perceptron on real health data, the **Breast Cancer Wisconsin** dataset, to predict if a breast tumor is malignant or benign.

Repository content:

| File | Content |
|---|---|
| `perceptron.py` | The `Perceptron` class, plus a test on random data |
| `notebook.ipynb` | The whole work: research, cleaning, exploratory analysis, PCA, modeling and evaluation |
| `data/raw/` | The original dataset and its description |
| `data/clean/` | The cleaned dataset, created by the notebook |
| `requirements.txt` | The Python libraries needed |


## Data and analysis

**The data.** 569 breast tumors, each described by 30 measurements taken on a microscope picture of the cells (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension, each given as a mean, a standard error and a "worst" value). The target is the diagnosis: 357 benign (62.7%) and 212 malignant (37.3%).

**Cleaning.** We removed the `id` column and an empty column (`Unnamed: 32`). There were no missing values and no duplicates. The diagnosis was turned into numbers (malignant = 1, benign = 0).

**Exploratory analysis.**
- Malignant tumors have bigger nuclei with a more irregular outline. `concave points`, `perimeter`, `radius` and `area` are the columns most linked to the diagnosis (correlation up to 0.79).
- There are many outliers (171 rows), but they are mostly very large malignant tumors, so we kept them.
- The columns are very redundant: 21 pairs have a correlation above 0.9 (for example radius, perimeter and area).

**Dimensionality reduction.** After standardization, a PCA reduced the 30 columns to **10 components that keep 95% of the information**.

**Results of our perceptron** (test set of 114 tumors):

| Metric | Score |
|---|---|
| Accuracy | 97.4% |
| Precision | 97.6% |
| Recall (cancers found) | 95.2% |
| Specificity | 98.6% |
| F1-score | 0.964 |
| ROC AUC | 0.996 |

40 cancers out of 42 were found, with a single false alarm. On 10 different train/test splits, the perceptron keeps an average accuracy of 96.7% and recall of 95.2%. Without PCA, it misses more cancers (93.3% recall on average).


## Tools used

- **Python 3.10**
- **NumPy**: the perceptron itself (weighted sum with `np.dot`, step function)
- **pandas**: loading, cleaning and exploring the data
- **Matplotlib** and **seaborn**: charts
- **scikit-learn**: only for the train/test split, the standardization, the PCA and the metrics. The model is our own class.
- **Jupyter Notebook**, **Git** and **GitHub**

To run the project:

```bash
pip install -r requirements.txt
python perceptron.py
jupyter notebook notebook.ipynb
```


## Conclusion

A single artificial neuron already gives very good results on this problem (97.4% accuracy, 95.2% recall), because the data is almost linearly separable: size and irregularity of the nuclei are enough to split most tumors with a straight line.

But the perceptron shows its limits for a medical use: it still misses some cancers, it never fully converges since the data is not perfectly separable, it gives no probability, and it treats a missed cancer and a false alarm the same way. To go further, we could lower the decision threshold to find more cancers, use the pocket algorithm, give more weight to malignant cases, or move to logistic regression, an SVM or a multilayer perceptron.

The main lesson of the project: data preparation (scaling, PCA) matters as much as the model, and in health, accuracy is not enough. The recall tells us how many patients we really help.


## Bibliography

- Rosenblatt, F. (1958). *The perceptron: A probabilistic model for information storage and organization in the brain*. Psychological Review, 65(6), 386-408.
- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- Breast Cancer Wisconsin (Diagnostic) Data Set, Kaggle: https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data
- *Perceptron Algorithm with Code Example - ML for beginners!* (YouTube video, project resources)
- *Gradient Descent - Simply Explained! ML for beginners with Code Example!* (YouTube video, project resources)
- Boruta_py: https://github.com/scikit-learn-contrib/boruta_py
- scikit-learn documentation, PCA: https://scikit-learn.org/stable/modules/decomposition.html#pca
- Institut du Cerveau, *Deep Learning (apprentissage profond)*: https://institutducerveau.org/lexique/deep-learning-apprentissage-profond


---

*Version française*

# Construction D’un Perceptron


## Contexte du projet

Ce projet a été réalisé à La Plateforme comme une introduction au Deep Learning. L'idée est de revenir au tout premier neurone artificiel, le **perceptron** inventé par Frank Rosenblatt en 1958, et de le construire nous-mêmes au lieu d'utiliser une librairie toute faite.

Le projet se fait en trois étapes :
1. Une courte recherche sur le Machine Learning et le Deep Learning, et sur le fonctionnement d'un perceptron (fonction mathématique, règle d'apprentissage, fonction d'activation, processus d'entraînement, limites).
2. Le développement de notre propre classe `Perceptron` en Python (orientée objet) et son test sur des données aléatoires.
3. L'utilisation de ce perceptron sur de vraies données de santé, le dataset **Breast Cancer Wisconsin**, pour prédire si une tumeur du sein est maligne ou bénigne.

Contenu du repository :

| Fichier | Contenu |
|---|---|
| `perceptron.py` | La classe `Perceptron`, avec un test sur des données aléatoires |
| `notebook.ipynb` | Tout le travail : recherche, nettoyage, analyse exploratoire, ACP, modélisation et évaluation |
| `data/raw/` | Le dataset d'origine et sa description |
| `data/clean/` | Le dataset nettoyé, créé par le notebook |
| `requirements.txt` | Les librairies Python nécessaires |


## Données et analyse

**Les données.** 569 tumeurs du sein, chacune décrite par 30 mesures prises sur une image des cellules au microscope (rayon, texture, périmètre, aire, régularité, compacité, concavité, points concaves, symétrie et dimension fractale, chacune donnée en moyenne, en erreur standard et en valeur "pire"). La cible est le diagnostic : 357 bénignes (62,7 %) et 212 malignes (37,3 %).

**Nettoyage.** Nous avons supprimé la colonne `id` et une colonne vide (`Unnamed: 32`). Il n'y avait ni valeurs manquantes ni doublons. Le diagnostic a été transformé en nombres (maligne = 1, bénigne = 0).

**Analyse exploratoire.**
- Les tumeurs malignes ont des noyaux plus gros avec un contour plus irrégulier. `concave points`, `perimeter`, `radius` et `area` sont les colonnes les plus liées au diagnostic (corrélation jusqu'à 0,79).
- Il y a beaucoup de valeurs aberrantes (171 lignes), mais ce sont surtout de très grosses tumeurs malignes, donc nous les avons gardées.
- Les colonnes sont très redondantes : 21 paires ont une corrélation supérieure à 0,9 (par exemple le rayon, le périmètre et l'aire).

**Réduction de dimension.** Après standardisation, une ACP a réduit les 30 colonnes à **10 composantes qui gardent 95 % de l'information**.

**Résultats de notre perceptron** (jeu de test de 114 tumeurs) :

| Métrique | Score |
|---|---|
| Accuracy | 97,4 % |
| Précision | 97,6 % |
| Recall (cancers trouvés) | 95,2 % |
| Spécificité | 98,6 % |
| F1-score | 0,964 |
| ROC AUC | 0,996 |

40 cancers sur 42 ont été trouvés, avec une seule fausse alerte. Sur 10 découpages train/test différents, le perceptron garde en moyenne 96,7 % d'accuracy et 95,2 % de recall. Sans ACP, il rate plus de cancers (93,3 % de recall en moyenne).


## Outils utilisés

- **Python 3.10**
- **NumPy** : le perceptron lui-même (somme pondérée avec `np.dot`, fonction en escalier)
- **pandas** : chargement, nettoyage et exploration des données
- **Matplotlib** et **seaborn** : graphiques
- **scikit-learn** : seulement pour la séparation train/test, la standardisation, l'ACP et les métriques. Le modèle est notre propre classe.
- **Jupyter Notebook**, **Git** et **GitHub**

Pour lancer le projet :

```bash
pip install -r requirements.txt
python perceptron.py
jupyter notebook notebook.ipynb
```


## Conclusion

Un seul neurone artificiel donne déjà de très bons résultats sur ce problème (97,4 % d'accuracy, 95,2 % de recall), parce que les données sont presque linéairement séparables : la taille et l'irrégularité des noyaux suffisent à séparer la plupart des tumeurs avec une ligne droite.

Mais le perceptron montre ses limites pour un usage médical : il rate encore quelques cancers, il ne converge jamais complètement car les données ne sont pas parfaitement séparables, il ne donne pas de probabilité, et il traite un cancer raté et une fausse alerte de la même façon. Pour aller plus loin, on pourrait baisser le seuil de décision pour trouver plus de cancers, utiliser l'algorithme pocket, donner plus de poids aux cas malins, ou passer à une régression logistique, un SVM ou un perceptron multicouche.

La principale leçon du projet : la préparation des données (standardisation, ACP) compte autant que le modèle, et en santé, l'accuracy ne suffit pas. C'est le recall qui nous dit combien de patients on aide vraiment.


## Bibliographie

- Rosenblatt, F. (1958). *The perceptron: A probabilistic model for information storage and organization in the brain*. Psychological Review, 65(6), 386-408.
- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- Breast Cancer Wisconsin (Diagnostic) Data Set, Kaggle : https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data
- *Perceptron Algorithm with Code Example - ML for beginners!* (vidéo YouTube, ressources du projet)
- *Gradient Descent - Simply Explained! ML for beginners with Code Example!* (vidéo YouTube, ressources du projet)
- Boruta_py : https://github.com/scikit-learn-contrib/boruta_py
- Documentation scikit-learn, ACP : https://scikit-learn.org/stable/modules/decomposition.html#pca
- Institut du Cerveau, *Deep Learning (apprentissage profond)* : https://institutducerveau.org/lexique/deep-learning-apprentissage-profond
