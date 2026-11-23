# Guide de soutenance complet — Building Perceptron

> Document de préparation orale pour **Axel, Romain et Dehlia**. Il reprend, en plus détaillé, les notes de présentateur intégrées dans `presentation/Building_Perceptron_FINAL.pptx` (volet **Notes** / **Mode Présentateur** de PowerPoint). Tous les chiffres proviennent de l'exécution de `notebook.ipynb`.

## Sommaire

1. [Organisation de la soutenance](#organisation-de-la-soutenance)
2. [Chiffres clés à connaître par cœur](#chiffres-clés-à-connaître-par-cœur)
3. [Partie d'Axel — diapositives 1 à 5](#partie-daxel--diapositives-1-à-5)
4. [Partie de Romain — diapositives 6 à 10](#partie-de-romain--diapositives-6-à-10)
5. [Préparation renforcée de Romain](#préparation-renforcée-de-romain)
6. [Partie de Dehlia — diapositives 11 à 14](#partie-de-dehlia--diapositives-11-à-14)
7. [Diapositive de clôture et questions](#diapositive-de-clôture-et-questions)
8. [Questions transversales (pour les trois)](#questions-transversales-pour-les-trois)
9. [Conseils pour l'oral](#conseils-pour-loral)

---
## Organisation de la soutenance

| Diapositives | Intervenant | Thème | Durée indicative |
|---|---|---|---|
| 1 à 5 | **Axel** *(hypothèse, voir ci-dessous)* | Titre, sommaire, projet, veille ML/DL, Perceptron | ≈ 5 min 30 |
| 6 à 10 | **Romain** | Dataset, traitement et nettoyage, analyse exploratoire (3 diapositives) | ≈ 8 min |
| 11 à 14 | **Dehlia** *(hypothèse, voir ci-dessous)* | PCA, modélisation, évaluation, conclusion | ≈ 7 min 30 |
| 15 | Les trois | Remerciements et questions | — |

> **Hypothèse de répartition :** aucun fichier du projet n'indique qui, d'Axel ou de Dehlia, présente les diapositives 1-5 et 11-14. Nous avons provisoirement attribué **1-5 à Axel** et **11-14 à Dehlia**. Si vous inversez, il suffit de changer le nom en tête des notes (ligne « A. INTERVENANT ») ; le reste des notes reste valable.

**Comment utiliser les notes dans PowerPoint :** ouvrir `Building_Perceptron_FINAL.pptx` → onglet **Diaporama** → **Mode Présentateur** (ou `Alt + F5`). Le public ne voit que la diapositive ; l'intervenant voit à côté le script, les explications et les questions. En édition, le volet **Notes** s'affiche via **Affichage → Notes**.

Chaque note de diapositive contient : **A.** intervenant et durée — **B.** script oral et transition — **C.** explications techniques (formules, lecture des graphiques) — **D.** questions possibles du professeur avec réponses — **E.** références au code.

---
## Chiffres clés à connaître par cœur

| Élément | Valeur | Où le retrouver |
|---|---|---|
| Fichier brut | 569 lignes × 33 colonnes (id, diagnosis, 30 mesures, Unnamed: 32 vide) | notebook § 4.2 |
| Données nettoyées | 569 × 30 variables + cible ; 0 ligne supprimée | notebook Partie 5 |
| Classes | 357 bénins (62,7 %) / 212 malins (37,3 %) ; B = 0, M = 1 | notebook § 6.1 |
| Valeurs manquantes | 569, toutes dans Unnamed: 32 ; 0 dans les mesures | notebook § 4.3 |
| Doublons | 0 (avec et sans id) | notebook § 4.3 |
| Zéros | 78 = 13 tumeurs (toutes bénignes) × 6 colonnes de concavité | notebook § 4.3 |
| Échelles | moyennes de ≈ 0,05 (concave points) à ≈ 655 (area) : × 13 000 | notebook § 6.2 |
| Outliers (1,5 × IQR) | 608 valeurs (3,6 %) ; 171 tumeurs dont 114 malignes | notebook § 6.5 |
| Corrélations | 21 paires |r| > 0,9 sur 435 ; radius/perimeter 0,998 | notebook § 6.6 |
| Lien avec la cible | concave points_worst 0,79 ; perimeter_worst 0,78 ; concave points_mean 0,78 | notebook § 6.7 |
| Séparation | 455 train / 114 test (72 B, 42 M), stratifiée, random_state=42 | notebook § 7.1 |
| PCA | 10 composantes = 95,21 % de variance ; PC1 = 44,6 %, PC2 = 18,5 % | notebook Partie 8 |
| Entraînement | 500 epochs ; 27 erreurs à l'epoch 1 puis ≈ 15 ; 97,80 % sur le train | notebook Partie 9 |
| Matrice de confusion | TN = 71, FP = 1, FN = 2, TP = 40 | notebook § 10.1 |
| Métriques test | Accuracy 97,37 % · Précision 97,56 % · Rappel 95,24 % · F1 96,39 % · Spécificité 98,61 % | notebook Partie 10 |
| Baseline « toujours bénin » | Accuracy 63,16 % ; rappel 0 % | notebook § 10.2 |
| Tests de la classe | Aléatoire 2D : 100 % train et test en 28 epochs ; 5D : 100 % ; AND ✓ (7 epochs) ; XOR ✗ (2/4) | notebook Partie 3 |

---
## Partie d'Axel — diapositives 1 à 5

### Diapositive 1 — Building Perceptron (titre)

**Intervenant :** Axel · **Durée :** 30 s

#### 1. Objectif
Présenter l'équipe, le sujet et la question à laquelle le projet répond.

#### 2. Explications complètes
- Perceptron : modèle de neurone artificiel proposé par Frank Rosenblatt en 1958, classifieur binaire (deux classes : 0 ou 1).
- Dataset : Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository, 569 tumeurs, 30 mesures, cible B (bénin) / M (malin).
- Tout le code est dans perceptron.py (le modèle) et notebook.ipynb (le projet complet, exécutable de haut en bas).
- Message clé du projet : un seul neurone, bien préparé, obtient 97,37 % d'accuracy sur 114 tumeurs de test, mais reste limité (linéaire, pas de probabilité).

#### 3. Script à prononcer
> Bonjour à toutes et à tous. Nous sommes Dehlia, Romain et Axel, et nous allons vous présenter notre projet « Building Perceptron ».
>
> L'idée du projet est simple : comprendre comment fonctionne un neurone artificiel, le Perceptron, en le programmant nous-mêmes en Python, puis vérifier s'il est capable de distinguer une tumeur du sein bénigne d'une tumeur maligne à partir de mesures réelles : le dataset Breast Cancer Wisconsin.
>
> Je vais d'abord vous présenter le projet et la veille, Romain présentera ensuite les données, leur nettoyage et l'analyse exploratoire, et Dehlia terminera par la réduction de dimension, la modélisation, les résultats et la conclusion.

#### 4. Raisonnement technique
Annoncer dès la première diapositive la question (un neurone peut-il classer des tumeurs ?) et la répartition donne un fil conducteur au jury.

#### 5. Code correspondant
- Fichiers : perceptron.py (classe Perceptron), notebook.ipynb (projet complet).
- Notebook : cellule d'en-tête « Building Perceptron — notebook tutoriel complet » (plan du projet).

#### 6. Graphiques et visuels
- Diapositive sans graphique de données.

#### 7. Formules importantes
- Aucune formule spécifique à cette diapositive.

#### 8-9. Questions pièges et réponses argumentées
**Q1. Pourquoi avoir choisi le Perceptron plutôt qu'un modèle plus performant ?**

Parce que c'est l'objectif pédagogique du sujet : comprendre la brique de base des réseaux de neurones en la codant nous-mêmes. Le Perceptron est assez simple pour être programmé en moins de 100 lignes et expliqué ligne par ligne, et il suffit à obtenir de bons résultats sur ce dataset presque linéairement séparable. Les modèles plus puissants sont cités dans nos pistes d'amélioration.

**Q2. Votre modèle peut-il servir à diagnostiquer un cancer ?**

Non. C'est un exercice pédagogique : 569 tumeurs de 1995, une seule séparation train/test, aucune validation clinique, et 2 cancers manqués sur 42 au test. Un outil médical demanderait des données récentes, une validation externe, des probabilités calibrées et une certification.

**Q3. Avez-vous utilisé une bibliothèque pour le Perceptron ?**

Non pour le modèle : la classe Perceptron est entièrement écrite par nous avec NumPy dans perceptron.py. Nous utilisons scikit-learn uniquement pour les outils autour du modèle : séparation train/test, standardisation, PCA et calcul des métriques.

#### 10. Transition
« Voici le plan que nous allons suivre. »

### Diapositive 2 — Sommaire

**Intervenant :** Axel · **Durée :** 30 s

#### 1. Objectif
Donner la structure de la présentation et la répartition entre les intervenants.

#### 2. Explications complètes
- Le plan suit la chaîne de traitement réelle du notebook : données brutes → contrôle qualité → nettoyage → EDA → séparation train/test → standardisation → PCA → Perceptron → métriques → conclusion.
- Correspondance plan / notebook : partie 1 et 2 (veille), partie 3 (classe et tests), parties 4-5 (dataset, nettoyage), partie 6 (EDA), parties 7-8 (préparation, PCA), partie 9 (entraînement), partie 10 (évaluation), partie 11 (conclusion).

#### 3. Script à prononcer
> Notre présentation suit les étapes d'un projet de Machine Learning.
>
> Nous commençons par le contexte et les objectifs, puis la veille : la différence entre Machine Learning et Deep Learning, et le fonctionnement du Perceptron.
>
> Ensuite, Romain présentera le dataset, son traitement et son nettoyage, puis l'analyse exploratoire en trois diapositives.
>
> Enfin, Dehlia présentera la réduction de dimensionnalité avec la PCA, l'entraînement de notre Perceptron, l'évaluation des résultats, et notre conclusion sur l'efficacité du Perceptron avec des solutions d'amélioration.

#### 4. Raisonnement technique
Le plan reprend l'ordre réel d'un projet de Machine Learning : chaque étape dépend de la précédente (on ne modélise pas avant d'avoir compris et préparé les données).

#### 5. Code correspondant
- Notebook : tableau « Plan » de la cellule d'en-tête (parties 1 à 11).

#### 6. Graphiques et visuels
- Diapositive sans graphique de données.

#### 7. Formules importantes
- Aucune formule spécifique à cette diapositive.

#### 8-9. Questions pièges et réponses argumentées
**Q1. Pourquoi faire l'analyse exploratoire avant la modélisation ?**

Parce que chaque constat de l'EDA justifie une décision de modélisation : le déséquilibre des classes impose de regarder le rappel et de stratifier ; les écarts d'échelle imposent la standardisation ; les fortes corrélations justifient la PCA. Modéliser sans EDA, c'est choisir ses traitements au hasard.

**Q2. Quelle est l'étape la plus importante du projet selon vous ?**

La préparation sans fuite de données : séparer train et test avant d'apprendre quoi que ce soit (standardisation, PCA, poids). Sinon le score de test serait artificiellement optimiste et ne mesurerait plus la capacité à généraliser.

**Q3. Comment vous êtes-vous répartis le travail ?**

Chacun présente une partie cohérente du pipeline : la veille et le modèle théorique, la donnée et son exploration, puis la modélisation et l'évaluation. Mais nous avons tous travaillé sur le notebook commun et chacun peut répondre sur l'ensemble du projet.

#### 10. Transition
« Commençons par le contexte du projet. »

### Diapositive 3 — Le projet : contexte et objectifs

**Intervenant :** Axel · **Durée :** 1 min

#### 1. Objectif
Expliquer pourquoi ce projet existe et ce que nous devions produire.

#### 2. Explications complètes
- Apprentissage supervisé : chaque exemple d'entraînement a une réponse connue (le diagnostic) ; le modèle apprend à reproduire cette réponse.
- Classification binaire : deux classes seulement, encodées B = 0 et M = 1.
- Programmation orientée objet : une classe regroupe des attributs (poids, biais, réglages) et des méthodes (fit, predict). Le même objet fonctionne pour 2, 5 ou 10 variables.

#### 3. Script à prononcer
> Ce projet s'inscrit dans notre Bachelor IA à La Plateforme. Le but n'est pas d'utiliser un modèle tout fait, mais de comprendre ce qui se passe à l'intérieur d'un neurone artificiel en le programmant nous-mêmes.
>
> Nous l'appliquons à un cas réel : 569 tumeurs du sein, décrites par 30 mesures calculées sur des images de cellules. La question est : un seul neurone peut-il distinguer une tumeur bénigne d'une tumeur maligne ?
>
> Nous avions quatre objectifs. Comprendre : faire une veille sur le Machine Learning, le Deep Learning et répondre aux questions théoriques sur le Perceptron. Programmer : écrire une classe Perceptron en Python orienté objet et la tester sur des données aléatoires. Analyser : nettoyer et explorer les données, puis les préparer avec la standardisation et la PCA. Évaluer : mesurer les performances avec plusieurs métriques et discuter les limites.
>
> Les livrables sont le fichier perceptron.py, le notebook complet, le README, les guides et cette présentation.

#### 4. Raisonnement technique
Les quatre objectifs (comprendre, programmer, analyser, évaluer) correspondent aux trois parties du sujet : veille, Perceptron codé à la main, application au dataset Wisconsin.

#### 5. Code correspondant
- perceptron.py : docstring du module (rappel du modèle et vocabulaire).
- README.md : objectifs, arborescence, livrables.

#### 6. Graphiques et visuels
- Diapositive sans graphique de données.

#### 7. Formules importantes
- Aucune formule spécifique à cette diapositive.

#### 8-9. Questions pièges et réponses argumentées
**Q1. Qu'est-ce que l'apprentissage supervisé ?**

C'est apprendre une fonction à partir d'exemples dont on connaît la réponse. Ici, chaque tumeur d'entraînement a son diagnostic. Le modèle ajuste ses paramètres pour reproduire ces réponses, puis on vérifie qu'il généralise sur des tumeurs qu'il n'a jamais vues (le test).

**Q2. Pourquoi programmer le Perceptron soi-même alors que scikit-learn en propose un ?**

Pour comprendre chaque étape : la somme pondérée, la fonction seuil et la règle de correction. Coder la boucle d'apprentissage oblige à comprendre ce qu'est une epoch, pourquoi on mélange les données et pourquoi le modèle peut ne pas converger. scikit-learn est utilisé seulement pour la préparation et les métriques.

**Q3. Pourquoi la programmation orientée objet ?**

Parce qu'un modèle a un état (les poids appris) et des actions (apprendre, prédire). La classe garde cet état entre fit() et predict() et offre la même interface que les bibliothèques professionnelles. On peut créer plusieurs modèles indépendants (données aléatoires, AND, XOR, Wisconsin) avec le même code.

#### 10. Transition
« Pour bien comprendre le Perceptron, il faut d'abord le situer dans le Machine Learning et le Deep Learning. »

### Diapositive 4 — Veille : Machine Learning et Deep Learning

**Intervenant :** Axel · **Durée :** 1 min 30

#### 1. Objectif
Définir et comparer ML et DL, puis donner trois situations où le Deep Learning est utilisé.

#### 2. Explications complètes
- Hiérarchie : IA ⊃ Machine Learning ⊃ Deep Learning. Le Perceptron est du Machine Learning ; un réseau de Perceptrons à plusieurs couches cachées relève du Deep Learning.
- Données structurées : tableau lignes × colonnes avec des variables qui ont un sens (notre cas). Données non structurées : images, sons, textes.
- Feature engineering : en ML classique, l'humain choisit et prépare les variables (ici, les 30 mesures ont été calculées par un logiciel d'analyse d'image). En DL, les couches les apprennent directement à partir des pixels.
- Les trois familles d'apprentissage : supervisé (notre cas), non supervisé (la PCA), par renforcement.

#### 3. Script à prononcer
> Le Machine Learning est une branche de l'intelligence artificielle où un programme apprend une règle à partir d'exemples, au lieu qu'un humain l'écrive. Par exemple, au lieu d'écrire « si le rayon dépasse 15, c'est malin », on donne des centaines de tumeurs déjà diagnostiquées et le modèle trouve lui-même la bonne combinaison de mesures.
>
> Le Deep Learning est un sous-ensemble du Machine Learning qui utilise des réseaux de neurones à plusieurs couches. Chaque couche apprend une représentation plus abstraite des données.
>
> La différence principale : en Machine Learning classique, les variables sont souvent préparées par l'humain et quelques centaines d'exemples suffisent ; en Deep Learning, le réseau apprend lui-même les variables, mais il faut beaucoup de données et de puissance de calcul, et le modèle est plus difficile à interpréter.
>
> Le Deep Learning est utilisé dans trois grandes situations : la vision par ordinateur, par exemple les voitures autonomes ou le jeu Quick, Draw! de Google ; le traitement du langage, comme la traduction ou les assistants conversationnels ; et la reconnaissance vocale, comme les sous-titres automatiques.
>
> Notre cas est un petit tableau structuré : un modèle simple est donc parfaitement adapté.

#### 4. Raisonnement technique
Situer le Perceptron dans l'IA évite une confusion fréquente : un neurone seul n'est pas du Deep Learning. Cela justifie aussi le choix d'un modèle simple pour un petit tableau structuré.

#### 5. Code correspondant
- notebook.ipynb : Partie 1 (§ 1.1 à 1.4), cellule Markdown « Initiation au Machine Learning et au Deep Learning ».

#### 6. Graphiques et visuels
- Tableau comparatif ML / DL et trois cartes d'applications.

#### 7. Formules importantes
- Aucune formule spécifique à cette diapositive.

#### 8-9. Questions pièges et réponses argumentées
**Q1. Le Perceptron est-il du Deep Learning ?**

Non. Un seul Perceptron est un neurone unique, sans couche cachée : c'est du Machine Learning classique. On parle de Deep Learning à partir de réseaux à plusieurs couches cachées. Le Perceptron est l'ancêtre et la brique de base de ces réseaux.

**Q2. Pourquoi ne pas avoir utilisé le Deep Learning sur ce dataset ?**

Le dataset est petit (569 lignes) et structuré (30 variables déjà calculées). Un réseau profond aurait beaucoup de paramètres pour peu d'exemples, donc un fort risque de surapprentissage, pour un gain probablement nul, puisqu'un modèle linéaire atteint déjà 97 %. Le DL est utile quand les données sont volumineuses et non structurées.

**Q3. Donnez un exemple concret de feature apprise par un réseau profond.**

En vision, les premières couches d'un réseau convolutif détectent des contours et des orientations, les couches suivantes des textures et des formes, et les dernières des objets entiers (un œil, une roue). Personne n'a programmé ces détecteurs : ils sont appris à partir des images.

**Q4. Quelle est la différence entre supervisé et non supervisé dans votre projet ?**

Le Perceptron est supervisé : il utilise le diagnostic pour corriger ses poids. La PCA est non supervisée : elle construit ses axes uniquement à partir des mesures, sans jamais regarder le diagnostic.

#### 10. Transition
« Justement, le modèle le plus simple de neurone est le Perceptron. Voyons comment il fonctionne. »

### Diapositive 5 — Veille 2 : le Perceptron

**Intervenant :** Axel · **Durée :** 2 min

#### 1. Objectif
Expliquer ce qu'est un Perceptron, sa fonction mathématique, son entraînement et ses limites (les 7 questions du sujet).

#### 2. Explications complètes
- Q1 — Définition : classifieur binaire supervisé, linéaire, à un seul neurone.
- Q2 — Lien biologique : dendrites → entrées ; synapses → poids ; corps cellulaire → somme ; seuil de déclenchement → activation ; axone → sortie. C'est une analogie, pas une simulation.
- Q3 — Fonction : z = Σ wᵢxᵢ + b puis ŷ = 1 si z ≥ 0, sinon 0.
- Q4 — Règle d'apprentissage : erreur = y − ŷ ∈ {−1, 0, +1} ; w ← w + η·erreur·x ; b ← b + η·erreur. Exemple : x = [2, 1], y = 1, ŷ = 0, η = 0,1 → w augmente de [0,2 ; 0,1] et b de 0,1.
- Q5 — Activation : fonction seuil de Heaviside. Les réseaux modernes utilisent sigmoïde, tanh ou ReLU, dérivables, pour la descente de gradient.
- Q6 — Entraînement : initialisation à 0, mélange, prédiction, correction si erreur, epochs, arrêt à 0 erreur ou au maximum. Théorème de convergence (Novikoff, 1962) : si les données sont linéairement séparables, le nombre de corrections est fini.
- Q7 — Limites : frontière linéaire (XOR impossible, Minsky et Papert, 1969), pas de probabilité, non-convergence si données non séparables, sensibilité à l'échelle des variables. Solution : Perceptron multicouche (MLP) avec activations non linéaires.
- Vérification dans le notebook : AND appris en 7 epochs ; XOR : 2 bonnes réponses sur 4 après 100 epochs.

#### 3. Script à prononcer
> Le Perceptron, inventé par Frank Rosenblatt en 1958, s'inspire du neurone biologique : les dendrites reçoivent des signaux, ce sont nos entrées x ; les synapses renforcent ou affaiblissent ces signaux, ce sont les poids w ; le corps cellulaire additionne tout, c'est la somme pondérée ; et le neurone ne s'active que si un seuil est dépassé, c'est la fonction d'activation.
>
> Mathématiquement, on calcule z, la somme des entrées multipliées par leurs poids, plus un biais b. Puis la fonction seuil répond 1 si z est positif ou nul, et 0 sinon. Par exemple, avec x égal à 2 et 1, des poids 0,5 et moins 0,2 et un biais de moins 0,3, on obtient z égal à 0,5, donc la réponse est 1.
>
> Pour apprendre, le Perceptron compare sa réponse à la vraie classe. S'il a raison, il ne change rien. S'il se trompe, il corrige chaque poids proportionnellement à l'erreur, à l'entrée et au taux d'apprentissage. Un passage complet sur les données s'appelle une epoch, et on recommence jusqu'à ne plus faire d'erreur, ou jusqu'à un nombre maximal d'epochs.
>
> Ses limites : il ne trace qu'une frontière linéaire, une droite ou un hyperplan. Il ne peut donc pas résoudre le problème XOR, ce que nous avons vérifié dans notre notebook. Il ne donne pas de probabilité, et il ne converge pas si les classes ne sont pas parfaitement séparables.

#### 4. Raisonnement technique
Comprendre la formule et la règle de correction est indispensable pour expliquer ensuite pourquoi il faut standardiser (échelle), pourquoi le modèle ne converge pas (données non séparables) et pourquoi les résultats sont limités (frontière linéaire).

#### 5. Code correspondant
- perceptron.py : méthode activation(z) (fonction seuil avec np.where) ; méthode fit(X, y) (lignes self.weights += self.learning_rate * error * X[i] et self.bias += self.learning_rate * error).
- notebook.ipynb : Partie 2 (Q1 à Q7) ; cellule du schéma (figure 01) ; § 3.4 tests AND / XOR (variables X_logic, y_and, y_xor, model_and, model_xor).

#### 6. Graphiques et visuels
- Schéma du Perceptron (figures/01_schema_perceptron.png) : entrées x₁…x₃, poids w₁…w₃, somme pondérée + biais, seuil, sortie 0/1.

#### 7. Formules importantes
- `z = w₁x₁ + w₂x₂ + … + wₙxₙ + b = Σ wᵢxᵢ + b = wᵀx + b`
- `ŷ = 1 si z ≥ 0, sinon 0`
- `w ← w + η (y − ŷ) x        b ← b + η (y − ŷ)`

#### 8-9. Questions pièges et réponses argumentées
**Q1. À quoi sert le biais ?**

Le biais décale la frontière de décision. Sans biais, la frontière w·x = 0 passerait obligatoirement par l'origine. C'est l'équivalent de l'ordonnée à l'origine dans l'équation d'une droite y = ax + b. On peut le voir comme le poids d'une entrée qui vaudrait toujours 1.

**Q2. Que se passe-t-il si le taux d'apprentissage est trop grand ou trop petit ?**

Dans un réseau entraîné par gradient, trop grand fait osciller ou diverger, trop petit rend l'apprentissage très lent. Pour le Perceptron initialisé à zéro, c'est un cas particulier : multiplier η multiplie tous les poids et le biais par le même facteur, donc les décisions sont identiques. Ce qui compte surtout, c'est le nombre d'epochs et l'ordre des exemples.

**Q3. Pourquoi le Perceptron ne peut-il pas apprendre XOR ?**

XOR vaut 1 pour (0,1) et (1,0), et 0 pour (0,0) et (1,1). Ces quatre points placés dans un plan forment les coins d'un carré où les 1 sont sur une diagonale et les 0 sur l'autre : aucune droite ne peut séparer les deux diagonales. Notre test le confirme : 2 bonnes réponses sur 4 après 100 epochs. Il faut au moins une couche cachée (MLP) pour résoudre XOR.

**Q4. Quelle différence entre la règle du Perceptron et la descente de gradient ?**

La règle du Perceptron ne corrige que les exemples mal classés et utilise une erreur discrète (−1, 0, +1), car la fonction seuil n'est pas dérivable. La descente de gradient minimise une fonction de coût continue et dérivable (par exemple avec une sigmoïde), et corrige aussi les exemples bien classés mais avec une faible confiance.

**Q5. Pourquoi la fonction seuil ne donne-t-elle pas une probabilité ?**

Elle renvoie seulement 0 ou 1. Une tumeur avec z = 0,01 et une autre avec z = 5 reçoivent la même réponse « malin », alors que la première est à la limite. Une sigmoïde transformerait z en un nombre entre 0 et 1 qui peut s'interpréter comme une probabilité : c'est la régression logistique.

#### 10. Transition
« Maintenant que nous savons comment fonctionne le modèle, Romain va vous présenter les données sur lesquelles nous l'avons appliqué. »

---
## Partie de Romain — diapositives 6 à 10

### Diapositive 6 — Notre dataset

**Intervenant :** Romain · **Durée :** 1 min 30

#### 1. Objectif
Présenter l'origine, la structure et la cible du dataset Breast Cancer Wisconsin.

#### 2. Explications complètes
- Source : UCI Machine Learning Repository, dataset n° 17 (Wolberg, Street, Mangasarian, 1995). Images de ponction à l'aiguille fine (FNA, fine needle aspirate).
- Fichier brut data/raw/bcw_data.csv : 569 lignes × 33 colonnes = id + diagnosis + 30 mesures + Unnamed: 32 (colonne vide).
- Les 10 mesures : radius (rayon moyen du centre au contour), texture (écart-type des niveaux de gris), perimeter, area, smoothness (variation locale du rayon), compactness (périmètre² / surface − 1), concavity (profondeur des parties concaves), concave points (nombre de parties concaves), symmetry, fractal_dimension (approximation de la « ligne de côte » − 1).
- Les 3 statistiques : _mean (moyenne), _se (erreur standard = écart-type / √n, mesure la variabilité entre cellules), _worst (moyenne des 3 plus grandes valeurs, donc les cellules les plus anormales).
- Classe positive M = 1 : convention qui place la classe à détecter en positif ; le rappel mesurera la proportion de tumeurs malignes détectées.
- Déséquilibre modéré 62,7 % / 37,3 % : un modèle qui répond toujours B aurait déjà 62,7 % d'accuracy (63,16 % sur notre test).

#### 3. Script à prononcer
> Merci Axel. Nous avons travaillé sur le dataset Breast Cancer Wisconsin Diagnostic, publié par l'Université du Wisconsin et disponible sur le dépôt UCI.
>
> Chaque ligne correspond à une tumeur. Un médecin a prélevé des cellules avec une aiguille fine, puis un logiciel a mesuré les noyaux des cellules visibles sur l'image.
>
> Le dataset contient 569 tumeurs et 30 variables numériques. Ces 30 variables viennent de 10 mesures : le rayon, la texture, le périmètre, la surface, la régularité du contour, la compacité, la concavité, le nombre de points concaves, la symétrie et la dimension fractale. Chaque mesure est déclinée en trois statistiques : la moyenne sur les cellules de l'image, l'erreur standard, qui mesure la variabilité, et la valeur « worst », c'est-à-dire la moyenne des trois plus grandes valeurs.
>
> La cible est le diagnostic : B pour bénin, M pour malin. Nous avons 357 tumeurs bénignes, soit 62,7 %, et 212 malignes, soit 37,3 %. Notre objectif est d'identifier les tumeurs malignes : ce sera notre classe positive.
>
> Le fichier contient aussi une colonne id, le numéro de l'échantillon, et une colonne vide. Je vais expliquer ce que nous en avons fait.

#### 4. Raisonnement technique

**Et si on ne l'avait pas fait ?**
- Sans comprendre mean / se / worst, on ne pourrait pas interpréter les corrélations (rayon, périmètre et surface redondants) ni expliquer les résultats.
- Sans définir la classe positive, les métriques précision et rappel n'auraient pas de sens médical.

**Alternatives possibles :**
- Encodage B = 1 / M = 0 : possible, mais le rappel mesurerait alors la détection des bénins.
- Version scikit-learn du dataset (load_breast_cancer) : mêmes mesures, sans colonne id, mais avec un encodage inversé (0 = malin).

#### 5. Code correspondant
- Fichier : data/raw/bcw_data.csv (brut) et data/raw/bcw_description.txt (description UCI des colonnes).
- notebook.ipynb : Partie 4, § 4.1 Présentation et § 4.2 Charger le fichier.
- Variables : DATA_PATH, df_raw (DataFrame brut, jamais modifié).
- Méthodes : pd.read_csv(DATA_PATH), df_raw.shape → (569, 33), df_raw.head().
- Graphique de la diapositive : graphique natif PowerPoint construit avec les effectifs de la cellule § 6.1 (variable counts).

#### 6. Graphiques et visuels
- Graphique en anneau : 357 bénins (62,7 %) et 212 malins (37,3 %). La part bleue est majoritaire, d'où la vigilance sur l'accuracy.

#### 7. Formules importantes
- `Proportion de malins = 212 / 569 = 37,3 %`
- `compactness = périmètre² / surface − 1`

#### 8-9. Questions pièges et réponses argumentées
**Q1. Que signifient exactement mean, se et worst ?**

Pour une image, le logiciel mesure chaque noyau visible. « mean » est la moyenne de la mesure sur tous les noyaux, « se » l'erreur standard, donc à quel point les noyaux sont différents entre eux, et « worst » la moyenne des trois plus grandes valeurs, c'est-à-dire les noyaux les plus anormaux. Par exemple, radius_worst élevé signifie qu'au moins quelques noyaux sont très gros.

**Q2. Pourquoi avoir choisi M = 1 et pas B = 1 ?**

Par convention, la classe positive est celle que l'on veut détecter. Avec M = 1, le rappel répond à la question importante : « parmi les tumeurs malignes, combien ont été détectées ? », et un faux négatif correspond à un cancer manqué. Mathématiquement, inverser l'encodage ne change pas l'accuracy, mais changerait le sens de la précision et du rappel.

**Q3. Le dataset est-il déséquilibré ? Est-ce un problème ?**

Il est modérément déséquilibré : 62,7 % de bénins. Ce n'est pas assez pour empêcher l'apprentissage, donc nous n'avons pas fait de rééchantillonnage. Mais cela impose deux précautions : stratifier la séparation train/test pour garder les mêmes proportions, et ne pas juger le modèle uniquement à l'accuracy, puisque répondre toujours « bénin » donne déjà environ 63 %.

**Q4. Les 30 variables sont-elles indépendantes ?**

Non, et c'est un point important de notre EDA : beaucoup sont très corrélées, par exemple rayon, périmètre et surface décrivent tous la taille. Nous avons trouvé 21 paires de variables avec une corrélation supérieure à 0,9. C'est ce qui justifiera la PCA.

**Q5. D'où viennent ces données et peut-on leur faire confiance ?**

Elles viennent de l'Université du Wisconsin, publiées en 1995 et utilisées comme référence en Machine Learning depuis. Elles sont propres et bien documentées, mais anciennes, issues d'un seul centre et peu nombreuses : c'est pourquoi nous ne généralisons pas nos conclusions à un usage clinique.

#### 10. Transition
« Avant d'analyser ces données, nous devions vérifier leur qualité : c'est l'étape de traitement et de nettoyage. »

### Diapositive 7 — Traitement et nettoyage

**Intervenant :** Romain · **Durée :** 2 min

#### 1. Objectif
Montrer chaque vérification de qualité, son constat et la décision prise.

#### 2. Explications complètes
- Types (df_raw.dtypes) : 31 float64 (30 mesures + Unnamed: 32, float car remplie de NaN), 1 int64 (id), 1 object (diagnosis, texte).
- Valeurs manquantes (df_raw.isna().sum()) : 569 au total, toutes dans Unnamed: 32 ; 0 dans les mesures.
- Doublons (df_raw.duplicated()) : 0 ; sur les mesures seules (sans id) : 0.
- id (df_raw['id'].nunique()) : 569 valeurs distinctes pour 569 lignes, entiers de 8 670 à 911 320 502.
- Zéros : 78 valeurs nulles = 13 tumeurs × 6 colonnes concavity_* et concave points_* ; cohérent : sans concavité, pas de point concave.
- Code de nettoyage : suppression des colonnes entièrement vides (df.columns[df.isna().all()]), drop de id, assertions de contrôle, y = df['diagnosis'].map({'B': 0, 'M': 1}), X = df.drop(columns='diagnosis').
- Ce qui n'est PAS fait au nettoyage, volontairement : imputation et standardisation, qui doivent être apprises sur le train seulement pour éviter la fuite de données ; suppression des outliers, décidée après l'EDA.

#### 3. Script à prononcer
> Avant toute analyse, nous avons contrôlé la qualité du fichier. Ce tableau résume chaque vérification, ce que nous avons constaté et la décision prise.
>
> Le fichier brut fait 569 lignes et 33 colonnes, alors que la description annonce un identifiant, un diagnostic et 30 mesures, donc 32 colonnes. La 33e colonne s'appelle Unnamed: 32 : elle est complètement vide, ses 569 valeurs sont manquantes. Elle vient d'une virgule en trop à la fin de chaque ligne du CSV. Nous l'avons supprimée.
>
> La colonne id contient 569 valeurs toutes différentes : c'est un numéro d'échantillon, sans aucune signification médicale. Si on la gardait, le modèle pourrait apprendre un lien artificiel entre un numéro et le diagnostic. Nous l'avons donc supprimée.
>
> Il n'y a aucune valeur manquante dans les 30 mesures, donc aucune imputation n'était nécessaire. Il n'y a aucun doublon, et nous avons vérifié les doublons sur les mesures seules, car avec un id unique, deux lignes identiques ne seraient jamais détectées.
>
> Les 30 mesures sont déjà numériques. Seul le diagnostic est du texte : nous l'avons encodé, B devient 0 et M devient 1. Enfin, 13 tumeurs ont une concavité égale à zéro : ce n'est pas une erreur, ce sont des contours sans creux, donc nous les avons conservées.
>
> Au final : 2 colonnes supprimées, aucune ligne perdue, et des données propres de 569 lignes, 30 variables et une cible.

#### 4. Raisonnement technique

**Et si on ne l'avait pas fait ?**
- Sans supprimer Unnamed: 32 : 569 NaN dans X, notre fit() lèverait une erreur « X contient des NaN », et StandardScaler/PCA échoueraient aussi.
- Sans supprimer id : une variable sans sens médical, d'échelle énorme (jusqu'à 9 × 10⁸), qui dominerait la première composante PCA et pourrait créer un lien artificiel avec le diagnostic.
- Sans encoder la cible : impossible de calculer l'erreur y − ŷ avec du texte.
- Sans vérifier les doublons : un doublon présent à la fois dans le train et le test gonflerait le score (le modèle aurait « vu » la réponse).

**Alternatives possibles :**
- Lire le CSV avec index_col=False ou usecols pour ne pas créer Unnamed: 32.
- Utiliser id comme index du DataFrame (df.set_index('id')) pour garder la traçabilité sans l'utiliser comme variable.
- Imputation par la moyenne, la médiane, ou par k plus proches voisins (KNNImputer) s'il y avait des manquants.

#### 5. Code correspondant
- notebook.ipynb : § 4.3 Contrôle qualité (cellule avec df_raw.dtypes, isna, duplicated, nunique) et Partie 5 Traitement et nettoyage.
- Variables : df_raw, measures (mesures seules), missing, df (copie nettoyée), empty_columns (['Unnamed: 32']), X (569 × 30), y (569 valeurs 0/1).
- Méthodes pandas : isna().sum(), duplicated().sum(), nunique(), value_counts(), drop(columns=..., errors='ignore'), map().
- Sécurités : assert df['diagnosis'].isin(['B', 'M']).all() ; assert df.isna().sum().sum() == 0. Dans perceptron.py, fit() refuse aussi les NaN (np.isfinite).

#### 6. Graphiques et visuels
- Tableau Vérification / Constat / Décision : 7 contrôles et leur décision. Bandeau de statistiques : 0 manquant, 0 doublon, 0 ligne supprimée, 2 colonnes supprimées.

#### 7. Formules importantes
- `569 × 33 (brut) → 569 × 30 (X) + 569 (y)`

#### 8-9. Questions pièges et réponses argumentées
**Q1. Pourquoi supprimer la colonne id ? Elle ne contient pas d'erreur.**

Parce qu'elle n'a aucune valeur prédictive : c'est un numéro administratif. La garder pose deux problèmes : elle ajoute une variable de bruit, et si les numéros ont été attribués dans un ordre lié au diagnostic (par exemple par date ou par service), le modèle pourrait apprendre ce lien artificiel, qui ne se généraliserait à aucune nouvelle tumeur. C'est une forme de fuite d'information.

**Q2. D'où vient la colonne Unnamed: 32 ?**

Chaque ligne du CSV se termine par une virgule. Pandas comprend qu'il y a une colonne de plus après cette virgule, sans nom et sans valeur, et la nomme « Unnamed: 32 » (32 étant son index, puisqu'on compte à partir de 0). Elle est vide à 100 %, donc on la supprime ; notre code supprime automatiquement toute colonne entièrement vide.

**Q3. Que feriez-vous s'il y avait des valeurs manquantes dans les mesures ?**

Après la séparation train/test, on calculerait la médiane de chaque variable sur le train uniquement, puis on remplacerait les valeurs manquantes du train et du test par ces médianes (SimpleImputer(strategy='median')). La médiane est robuste aux valeurs extrêmes. Si une ligne avait beaucoup de manquants, on pourrait aussi la supprimer. Calculer la médiane sur tout le dataset serait une fuite de données.

**Q4. Pourquoi chercher les doublons sans la colonne id ?**

Parce que id est unique : deux lignes avec exactement les mêmes mesures mais des id différents seraient considérées comme distinctes par duplicated(). Les vrais doublons sont des tumeurs aux mesures identiques. Nous avons vérifié les deux : 0 doublon dans les deux cas.

**Q5. Les zéros dans la concavité sont-ils des valeurs manquantes déguisées ?**

Non. Les 78 zéros concernent les 13 mêmes tumeurs sur les 6 colonnes de concavité et de points concaves. C'est cohérent : un contour sans creux a une concavité nulle et donc zéro point concave. Ces 13 tumeurs sont d'ailleurs toutes bénignes, ce qui est cohérent avec l'EDA (les malins ont des contours creusés). Les remplacer fausserait les données.

**Q6. Pourquoi utiliser map() pour encoder le diagnostic plutôt qu'un LabelEncoder ?**

map({'B': 0, 'M': 1}) est explicite : on choisit nous-mêmes quelle classe vaut 1. Un LabelEncoder trie les classes par ordre alphabétique (B = 0, M = 1, donc le même résultat ici) mais le choix serait implicite. Pour deux classes, map est le plus simple et le plus lisible.

#### 10. Transition
« Les données sont propres. Nous pouvons maintenant les explorer pour comprendre ce qui distingue une tumeur bénigne d'une tumeur maligne. »

### Diapositive 8 — Analyse exploratoire (1/3) : distributions et échelles

**Intervenant :** Romain · **Durée :** 1 min 30

#### 1. Objectif
Montrer que certaines variables séparent bien les classes et que les échelles imposent une standardisation.

#### 2. Explications complètes
- Histogramme : découpe les valeurs en intervalles (bins = 25) et compte les observations dans chacun. density=True normalise l'aire à 1 pour comparer des formes malgré des effectifs différents (357 contre 212). alpha=0.6 rend le recouvrement visible.
- Médianes par classe (df.groupby('diagnosis').median()) : radius_mean 12,20 (B) / 17,33 (M) ; texture_mean 17,39 / 21,46 ; concave points_mean 0,023 / 0,086 ; smoothness_mean 0,091 / 0,102.
- Asymétrie : plusieurs distributions ont une longue queue vers la droite, surtout chez les malins (skewness d'area_se ≈ 5,4).
- Échelles : moyenne d'area_mean ≈ 654,9 ; moyenne de concave points_mean ≈ 0,049 ; rapport ≈ 13 400 (valeur imprimée par le notebook : 13 387).
- L'EDA est descriptive : faite sur les 569 lignes, elle n'apprend aucun paramètre du modèle, donc pas de fuite de données. Le scaler, la PCA et les poids seront appris sur le train seulement.

#### 3. Script à prononcer
> L'analyse exploratoire, ou EDA, sert à comprendre les données avant de modéliser. Chaque constat va justifier une décision pour la suite.
>
> À gauche, nous avons superposé les distributions des tumeurs bénignes, en bleu, et malignes, en rouge, pour quatre variables. Pour le rayon moyen et le nombre de points concaves, les deux distributions sont nettement décalées : le rayon médian est de 12,2 chez les bénins contre 17,3 chez les malins. Ce sont des variables très discriminantes : les tumeurs malignes ont des noyaux plus gros et plus irréguliers.
>
> À l'inverse, pour la régularité du contour, smoothness, les deux distributions se superposent presque : seule, cette variable ne permet pas de classer. Aucune variable ne sépare parfaitement les classes, mais leur combinaison devrait y parvenir, et c'est exactement ce que fait la somme pondérée du Perceptron.
>
> À droite, l'échelle logarithmique montre que les variables ont des ordres de grandeur très différents : la surface moyenne vaut environ 655 alors que les points concaves valent environ 0,05, soit un rapport de 13 000. Sans correction, la surface dominerait le calcul du Perceptron uniquement à cause de son unité. Nous devrons donc standardiser.

#### 4. Raisonnement technique

**Et si on ne l'avait pas fait ?**
- Sans regarder les distributions : on ne saurait pas si un modèle linéaire a une chance de fonctionner.
- Sans repérer les écarts d'échelle : on oublierait de standardiser et le Perceptron serait dominé par area et perimeter.

**Alternatives possibles :**
- Graphiques de densité lissée (KDE) ou violin plots à la place des histogrammes.
- Tests statistiques (Mann-Whitney) pour quantifier la différence entre B et M.
- Normalisation min-max (valeurs entre 0 et 1) au lieu de la standardisation.

#### 5. Code correspondant
- notebook.ipynb : Partie 6, § 6.2 Statistiques descriptives et échelles (figure 04) et § 6.3 Distributions par classe (figure 05).
- Variables : desc (X.describe()), mean_cols (les 10 colonnes _mean), selected (4 variables affichées), COLOR_B / COLOR_M (couleurs).
- Méthodes : X.describe(), plt.hist(..., bins=25, density=True, alpha=0.6), plt.yscale('log'), df.groupby('diagnosis')[selected].median().

#### 6. Graphiques et visuels
- Histogrammes (figures/05_distributions_par_classe.png) : axe x = valeur de la mesure, axe y = densité. Deux couleurs : bleu = bénin, rouge = malin. Plus les deux « bosses » sont éloignées, plus la variable est discriminante.
- Échelles (figures/04_echelles_variables.png) : moyenne des 10 variables _mean sur échelle logarithmique (chaque graduation = ×10).

#### 7. Formules importantes
- `Standardisation à venir : x' = (x − μ_train) / σ_train`
- `Rapport d'échelle = 654,9 / 0,049 ≈ 13 400`

#### 8-9. Questions pièges et réponses argumentées
**Q1. Pourquoi utiliser density=True dans les histogrammes ?**

Parce qu'il y a 357 bénins et seulement 212 malins. En effectifs bruts, la distribution des bénins paraîtrait plus haute simplement parce qu'ils sont plus nombreux. La densité normalise chaque histogramme pour que son aire vaille 1 : on compare alors les formes et les positions, pas les tailles d'échantillon.

**Q2. Qu'est-ce qu'une variable discriminante ?**

Une variable dont les valeurs diffèrent nettement entre les classes, avec peu de recouvrement. Ici, le rayon ou les points concaves : connaître leur valeur renseigne beaucoup sur le diagnostic. Smoothness, au contraire, a des distributions presque identiques dans les deux classes.

**Q3. Pourquoi la différence d'échelle pose-t-elle un problème au Perceptron ?**

Le Perceptron calcule z = Σ wᵢxᵢ + b et corrige w avec η·erreur·x. Une variable de l'ordre de 1 000 produit des contributions et des corrections 10 000 fois plus grandes qu'une variable de l'ordre de 0,05. L'apprentissage serait dominé par les grandes variables, quelle que soit leur importance réelle. La standardisation met toutes les variables sur la même échelle (moyenne 0, écart-type 1).

**Q4. Faire l'EDA sur tout le dataset, n'est-ce pas une fuite de données ?**

Non, tant qu'on n'apprend aucun paramètre à partir de ces statistiques. L'EDA sert à comprendre et à choisir des méthodes (standardiser, faire une PCA). Les valeurs effectivement utilisées par le modèle — moyennes et écarts-types du scaler, axes de la PCA, poids — sont calculées uniquement sur le train. Une approche encore plus stricte serait de faire l'EDA sur le train seul.

**Q5. Pourquoi une échelle logarithmique sur le graphique de droite ?**

Parce que les valeurs vont de 0,05 à 655. Sur une échelle linéaire, toutes les petites barres seraient écrasées à zéro et invisibles. L'échelle logarithmique affiche chaque facteur 10 avec le même espace, ce qui rend toutes les variables lisibles et montre l'ampleur des écarts.

#### 10. Transition
« Les histogrammes montrent les formes des distributions ; pour comparer plus précisément les deux classes et repérer les valeurs extrêmes, nous avons utilisé des boxplots. »

### Diapositive 9 — Analyse exploratoire (2/3) : comparaison B / M et outliers

**Intervenant :** Romain · **Durée :** 1 min 30

#### 1. Objectif
Comparer les classes avec des boxplots, quantifier les valeurs atypiques et justifier leur conservation.

#### 2. Explications complètes
- Boxplot : boîte = de Q1 (25e percentile) à Q3 (75e percentile) ; trait central = médiane ; moustaches = jusqu'à la dernière valeur dans [Q1 − 1,5·IQR ; Q3 + 1,5·IQR] ; points = valeurs au-delà (outliers).
- Règle de Tukey : IQR = Q3 − Q1 ; outlier si x < Q1 − 1,5·IQR ou x > Q3 + 1,5·IQR.
- Résultats : 608 valeurs atypiques sur 17 070 (569 × 30) = 3,6 % ; 171 tumeurs avec au moins un outlier (114 M, 57 B) ; variables les plus touchées : area_se (65), radius_se (38), perimeter_se (38), area_worst (35).
- Les variables _se et de taille ont des distributions très asymétriques à droite, ce qui produit mécaniquement des outliers « hauts ».
- Pourquoi la conservation est sans danger pour notre pipeline : la standardisation ramène les échelles, la PCA résume l'information, et le Perceptron ne corrige ses poids que sur les erreurs.

#### 3. Script à prononcer
> Ces boxplots comparent les bénins et les malins sur quatre variables. La boîte contient les 50 % de valeurs centrales, le trait au milieu est la médiane, et les points isolés sont des valeurs atypiques.
>
> Pour le rayon, la surface, la concavité et les points concaves « worst », la boîte des malins est nettement au-dessus de celle des bénins, avec très peu de recouvrement. Cela confirme que les tumeurs malignes ont des noyaux plus grands et des contours plus creusés.
>
> Nous avons ensuite compté les valeurs atypiques avec la règle de l'écart interquartile : une valeur est atypique si elle s'éloigne de plus d'une fois et demie l'écart interquartile au-delà des quartiles. Nous en trouvons 608, soit 3,6 % des valeurs, réparties sur 171 tumeurs, dont 114 malignes, donc deux tiers.
>
> Nous avons décidé de conserver ces valeurs. Ce ne sont pas des erreurs de saisie mais de vraies mesures, souvent de grosses tumeurs malignes : elles sont informatives. Les supprimer reviendrait à retirer 30 % des données, surtout des cancers, et rendrait le problème artificiellement facile.

#### 4. Raisonnement technique

**Et si on ne l'avait pas fait ?**
- Sans analyse des outliers, on risquerait soit de les supprimer à tort (perte de 30 % des données, surtout des malins), soit d'ignorer de vraies erreurs.

**Alternatives possibles :**
- Écrêtage (winsorizing) : remplacer les valeurs au-delà d'un percentile par ce percentile.
- Transformation logarithmique des variables très asymétriques (area, *_se).
- RobustScaler (médiane / IQR) au lieu de StandardScaler.
- Détection par z-score (|z| > 3) ou par méthodes multivariées (Isolation Forest).

#### 5. Code correspondant
- notebook.ipynb : § 6.4 Comparaison B / M (figure 06) et § 6.5 Valeurs atypiques — règle de l'IQR (figure 07).
- Variables : box_vars, q1, q3, iqr, is_outlier (tableau True/False 569 × 30), rows_with_outlier, top_out.
- Méthodes : ax.boxplot([...], tick_labels=['B', 'M'], patch_artist=True), X.quantile(0.25), X.quantile(0.75), is_outlier.any(axis=1).

#### 6. Graphiques et visuels
- Boxplots (figures/06_boxplots_B_M.png) pour radius_mean, area_mean, concavity_mean, concave points_worst : bleu = B, rouge = M. Les points au-dessus des moustaches sont les outliers.
- Dans le notebook : barres horizontales des 10 variables avec le plus d'outliers (figures/07_outliers_iqr.png).

#### 7. Formules importantes
- `IQR = Q3 − Q1`
- `Outlier ⇔ x < Q1 − 1,5 × IQR  ou  x > Q3 + 1,5 × IQR`
- `608 / 17 070 = 3,6 %  ;  114 / 171 = 67 % de malins parmi les tumeurs atypiques`

#### 8-9. Questions pièges et réponses argumentées
**Q1. Pourquoi ne pas supprimer les outliers ?**

Parce qu'ils sont réels et informatifs. Ce sont surtout de grosses tumeurs malignes (114 des 171 tumeurs concernées). Les supprimer ferait perdre 30 % des lignes et surtout des cas malins, ce qui biaiserait le modèle vers des cas faciles et le rendrait incapable de traiter les tumeurs extrêmes en conditions réelles. On supprime un outlier quand c'est une erreur (unité, saisie, capteur), pas quand c'est un cas rare.

**Q2. Comment distinguer une erreur de mesure d'une vraie valeur extrême ?**

En vérifiant la plausibilité physique et la cohérence : une surface négative ou un rayon de 500 seraient des erreurs. Ici, les valeurs extrêmes restent plausibles, cohérentes entre elles (une grande surface va avec un grand rayon et un grand périmètre) et liées au diagnostic. Aucune valeur n'est impossible.

**Q3. Pourquoi 1,5 fois l'IQR ?**

C'est la convention proposée par John Tukey. Pour une distribution normale, cela correspond à environ ± 2,7 écarts-types, soit environ 0,7 % de valeurs signalées. C'est une règle de repérage, pas une règle de suppression. Avec des distributions asymétriques comme les nôtres, beaucoup plus de valeurs dépassent le seuil.

**Q4. Les outliers ne vont-ils pas perturber la standardisation ?**

Ils augmentent un peu l'écart-type, donc les valeurs standardisées des tumeurs normales sont légèrement comprimées. Dans notre cas, cela n'empêche pas le modèle d'atteindre 97 % d'accuracy. Une alternative serait le RobustScaler, qui utilise la médiane et l'IQR au lieu de la moyenne et de l'écart-type.

**Q5. Que montre un boxplot qu'un histogramme ne montre pas bien ?**

Il résume la distribution en cinq valeurs (minimum des moustaches, Q1, médiane, Q3, maximum des moustaches) et isole explicitement les valeurs atypiques. Il permet de comparer côte à côte plusieurs groupes de façon compacte, alors que l'histogramme montre mieux la forme détaillée (asymétrie, plusieurs pics).

#### 10. Transition
« Après avoir comparé les variables une par une, il reste à étudier leurs relations entre elles : ce sont les corrélations. »

### Diapositive 10 — Analyse exploratoire (3/3) : corrélations

**Intervenant :** Romain · **Durée :** 1 min 30

#### 1. Objectif
Montrer la redondance entre variables et le lien avec le diagnostic, pour justifier la PCA.

#### 2. Explications complètes
- Corrélation de Pearson : r = cov(a, b) / (σa · σb), entre −1 et 1. Elle mesure une relation LINÉAIRE ; r ≈ 0 ne signifie pas absence de toute relation.
- Top corrélations entre variables : radius_mean / perimeter_mean 0,998 ; radius_worst / perimeter_worst 0,994 ; radius_mean / area_mean 0,987 ; perimeter_mean / area_mean 0,987.
- 21 paires sur 435 (= 30 × 29 / 2) avec |r| > 0,9 : multicolinéarité forte.
- Corrélation avec la cible (X.corrwith(y), corrélation point-bisériale) : concave points_worst 0,794 ; perimeter_worst 0,783 ; concave points_mean 0,777 ; radius_worst 0,776 ; perimeter_mean 0,743. 15 variables sur 30 ont r > 0,5. Les plus faibles : smoothness_se −0,067, fractal_dimension_mean −0,013, texture_se −0,008, symmetry_se −0,007.
- Lien avec la suite : la PCA transforme ces variables corrélées en composantes non corrélées ; 10 composantes conservent 95,21 % de la variance.

#### 3. Script à prononcer
> Cette matrice montre la corrélation entre les dix variables moyennes. Le rouge foncé indique une corrélation proche de 1 : les deux variables augmentent ensemble.
>
> Le rayon, le périmètre et la surface sont corrélés à 0,99 : c'est logique, ils mesurent tous la taille du noyau, puisque le périmètre vaut environ 2 pi r et la surface pi r au carré. De même, la concavité, les points concaves et la compacité sont fortement liés, car ils décrivent tous la forme du contour.
>
> Sur les 30 variables, 21 paires ont une corrélation supérieure à 0,9. Beaucoup de variables apportent donc la même information : c'est de la redondance.
>
> À droite, la corrélation de chaque variable avec le diagnostic : les plus liées sont les points concaves « worst », à 0,79, le périmètre « worst », les points concaves moyens et le rayon « worst ». Ce sont la taille et l'irrégularité du contour qui annoncent une tumeur maligne.
>
> Conclusion de l'EDA : les classes sont modérément déséquilibrées, les échelles très différentes, les outliers informatifs et les variables très redondantes. D'où nos décisions : stratifier et surveiller le rappel, standardiser, garder les outliers, et réduire la dimension avec une PCA.

#### 4. Raisonnement technique

**Et si on ne l'avait pas fait ?**
- Sans étude des corrélations, la PCA paraîtrait arbitraire ; on ne saurait pas que 30 variables ne contiennent en réalité que quelques informations indépendantes.
- Sans corrélation avec la cible, on ne saurait pas quelles mesures portent le signal (taille, concavité).

**Alternatives possibles :**
- Corrélation de Spearman (sur les rangs), plus robuste aux outliers et aux relations non linéaires monotones.
- Sélection de variables : supprimer une variable de chaque paire |r| > 0,9, ou garder les k variables les plus corrélées à la cible.
- Facteur d'inflation de la variance (VIF) pour mesurer la multicolinéarité.

#### 5. Code correspondant
- notebook.ipynb : § 6.6 Corrélations entre variables (figure 08), § 6.7 Corrélation avec le diagnostic (figure 09), puis le tableau « Bilan de l'EDA ».
- Variables : corr (matrice 10 × 10), short (noms raccourcis), corr_all (30 × 30 en valeur absolue), upper (triangle supérieur, 435 paires), corr_target.
- Méthodes : X[mean_cols].corr(), plt.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1), np.triu(..., k=1), .stack(), X.corrwith(y).

#### 6. Graphiques et visuels
- Carte de chaleur (figures/08_correlations.png) : rouge = corrélation positive forte, bleu = négative, blanc = nulle. La diagonale vaut toujours 1 (une variable avec elle-même). Le bloc rouge en haut à gauche = radius / perimeter / area.
- Barres (graphique natif) : top 5 des corrélations avec le diagnostic. Figure complète des 30 variables dans le notebook (figures/09_correlation_cible.png).

#### 7. Formules importantes
- `r = cov(a, b) / (σa · σb) ∈ [−1 ; 1]`
- `Nombre de paires = 30 × 29 / 2 = 435`
- `périmètre ≈ 2πr ; surface ≈ πr²`

#### 8-9. Questions pièges et réponses argumentées
**Q1. Corrélation signifie-t-elle causalité ?**

Non. Une forte corrélation entre les points concaves et le diagnostic malin ne prouve pas que les creux « causent » le cancer. Elle indique seulement que les deux varient ensemble ; biologiquement, c'est plutôt la tumeur maligne qui provoque des noyaux irréguliers. Pour la prédiction, une corrélation suffit ; pour expliquer un mécanisme, il faudrait une étude causale.

**Q2. Pourquoi des variables très corrélées posent-elles problème ?**

Elles apportent la même information plusieurs fois. Pour un modèle linéaire, cela rend les poids instables et difficiles à interpréter : l'importance de la taille peut être répartie arbitrairement entre rayon, périmètre et surface. Cela augmente aussi le nombre de paramètres sans ajouter d'information. La PCA résout cela en créant des axes non corrélés.

**Q3. Pourquoi ne pas simplement supprimer les variables redondantes ?**

C'est une alternative valable : on pourrait garder seulement le rayon et supprimer le périmètre et la surface. Mais il faut choisir manuellement un seuil et une variable à garder dans chaque groupe, et on perd la petite information propre à chaque variable. La PCA fait ce regroupement automatiquement et quantifie l'information conservée (95,21 %).

**Q4. Pourquoi ne montrer que les 10 variables _mean dans la carte de chaleur ?**

Pour la lisibilité : une matrice 30 × 30 contient 900 cases illisibles sur une diapositive. Les 10 variables _mean montrent déjà la structure (blocs taille et forme). Le calcul des 21 paires très corrélées, lui, porte bien sur les 30 variables.

**Q5. Que signifie une corrélation avec une variable binaire (0/1) ?**

C'est la corrélation point-bisériale : la corrélation de Pearson entre une variable continue et une variable 0/1. Elle est d'autant plus grande que les moyennes des deux groupes sont éloignées par rapport à la dispersion. Une valeur de 0,79 signifie que les points concaves « worst » sont nettement plus élevés chez les malins.

#### 10. Transition
« Dehlia va maintenant vous montrer comment nous avons préparé les données sans fuite et réduit leur dimension avec la PCA. »

---
## Préparation renforcée de Romain

Cette section reprend chaque notion des diapositives 6 à 10 sous la forme : **ce que c'est → ce que nous avons constaté → pourquoi nous l'avons fait → ce qui se passerait sinon → alternatives**.

### 1. Les 569 observations et les 30 variables (confirmé dans nos fichiers)
- **Constat :** `df_raw.shape` → `(569, 33)`. Après nettoyage : `X.shape` → `(569, 30)`. Le fichier `data/raw/bcw_description.txt` (description UCI) confirme : 1) ID, 2) Diagnosis, 3-32) dix mesures × trois statistiques.
- **Une ligne = une tumeur** (une image de ponction), pas un patient suivi dans le temps.
- **10 mesures × 3 statistiques :** `_mean` (moyenne sur les noyaux de l'image), `_se` (erreur standard : variabilité entre noyaux), `_worst` (moyenne des trois plus grandes valeurs : les noyaux les plus anormaux).
- **Piège :** « 30 variables indépendantes » est faux : elles sont très corrélées (voir point 9).

### 2. Diagnostics bénins et malins
- **Bénin (B)** : tumeur non cancéreuse, ne s'étend pas. **Malin (M)** : tumeur cancéreuse.
- **Constat :** 357 B (62,7 %) et 212 M (37,3 %) → déséquilibre modéré.
- **Pourquoi c'est important :** une stratégie « toujours bénin » atteint 63 % d'accuracy sans détecter aucun cancer → on regarde le **rappel** et la **matrice de confusion**, et on **stratifie** la séparation train/test.
- **Sinon :** on pourrait présenter un modèle à 63 % comme « correct » alors qu'il est inutile.
- **Alternatives (si le déséquilibre était fort) :** sur-échantillonnage (SMOTE), sous-échantillonnage, pondération des classes.

### 3. Le rôle de la colonne `id`
- **Ce que c'est :** numéro d'identification de l'échantillon (entiers de 8 670 à 911 320 502), `int64`, **569 valeurs uniques**.
- **Décision :** supprimée de `X` (`df.drop(columns=["id"])`).
- **Pourquoi :** aucune signification médicale. Si les numéros suivent un ordre lié au diagnostic (date, service), le modèle apprendrait un **raccourci artificiel** qui ne fonctionnerait pas sur de nouvelles tumeurs. De plus, son échelle (jusqu'à 9 × 10⁸) écraserait les autres variables avant standardisation et pèserait sur la PCA.
- **Sinon :** variable de bruit, risque de fuite d'information, résultats non généralisables.
- **Alternative :** garder `id` comme **index** du DataFrame (`set_index("id")`) pour la traçabilité, sans l'utiliser comme variable.

### 4. Les valeurs manquantes
- **Constat :** `df_raw.isna().sum().sum()` → **569**, toutes dans la colonne `Unnamed: 32` ; **0** dans les 30 mesures.
- **Origine de `Unnamed: 32` :** chaque ligne du CSV se termine par une virgule ; pandas crée une colonne sans nom (index 32), entièrement vide.
- **Décision :** suppression des colonnes 100 % vides ; **aucune imputation**.
- **Sinon :** notre `fit()` lèverait l'erreur « X contient des NaN » ; `StandardScaler` et `PCA` échoueraient aussi.
- **S'il y avait eu des manquants :** imputer par la **médiane calculée sur le train uniquement** (`SimpleImputer(strategy="median")`, `fit` sur train, `transform` sur test), ou supprimer les lignes trop incomplètes. Calculer la médiane sur les 569 lignes serait une **fuite de données**.

### 5. Les doublons
- **Constat :** `df_raw.duplicated().sum()` → 0 ; sur les mesures seules (sans `id`) → 0.
- **Pourquoi vérifier sans `id` :** `id` étant unique, deux lignes aux mesures identiques ne seraient jamais vues comme doublons.
- **Sinon :** un doublon réparti entre train et test ferait « voir » au modèle une tumeur du test pendant l'apprentissage → score gonflé.
- **Alternative :** détection de quasi-doublons (mesures presque identiques) avec une distance.

### 6. Les types de données
- **Constat :** 31 `float64` (30 mesures + `Unnamed: 32`, float car remplie de NaN), 1 `int64` (`id`), 1 `object` (`diagnosis`).
- **Pourquoi c'est important :** le Perceptron ne calcule qu'avec des nombres ; un nombre stocké en texte (par exemple `"12,5"` avec une virgule) ferait échouer les calculs.
- **Résultat :** les mesures sont déjà numériques ; seule la cible doit être encodée.

### 7. Les colonnes supprimées
- **Deux colonnes :** `Unnamed: 32` (vide) et `id` (identifiant). **Aucune mesure supprimée, aucune ligne supprimée.**
- **Pourquoi ne pas supprimer de mesures redondantes ?** On laisse la PCA résumer l'information, plutôt que de choisir manuellement quelles variables jeter.

### 8. L'encodage de la cible
- **Code :** `y = df["diagnosis"].map({"B": 0, "M": 1})`.
- **Pourquoi M = 1 :** la classe positive est celle qu'on cherche à détecter. Le rappel mesure alors la part de cancers détectés ; un faux négatif = un cancer manqué.
- **Sinon (texte conservé) :** impossible de calculer l'erreur `y − ŷ` dans la règle du Perceptron.
- **Alternatives :** `LabelEncoder` (ordre alphabétique, même résultat ici mais implicite), `pd.get_dummies` (inutile pour deux classes).

### 9. Les distributions
- **Histogrammes (`density=True`)** : comparent la **forme** des distributions B et M malgré des effectifs différents.
- **Constat :** `radius_mean` (médiane 12,2 vs 17,3) et `concave points_mean` (0,023 vs 0,086) très discriminants ; `texture_mean` un peu ; `smoothness_mean` presque pas. Plusieurs distributions asymétriques à droite.
- **Conséquence :** aucune variable seule ne suffit, mais leur **combinaison pondérée** (exactement ce que fait le Perceptron) devrait séparer les classes.
- **Échelles :** moyennes de 0,05 à 655 → **standardisation obligatoire**.

### 10. Les corrélations
- **Pearson :** `r = cov(a, b) / (σa σb)`, entre −1 et 1, mesure une relation **linéaire**.
- **Constat :** radius / perimeter / area ≈ 0,99 (même information : la taille, car P ≈ 2πr et A ≈ πr²) ; concavity / concave points / compactness très liés (forme). **21 paires |r| > 0,9 sur 435.**
- **Lien avec la cible :** concave points_worst 0,79 ; perimeter_worst 0,78 ; concave points_mean 0,78 ; radius_worst 0,78 ; perimeter_mean 0,74. 15 variables sur 30 ont r > 0,5.
- **Conséquence :** forte redondance → **PCA**.
- **Piège :** corrélation ≠ causalité.

### 11. Les outliers
- **Règle de Tukey :** outlier si `x < Q1 − 1,5 IQR` ou `x > Q3 + 1,5 IQR`.
- **Constat :** 608 valeurs (3,6 %), 171 tumeurs dont **114 malignes** ; variables `_se` et de taille les plus touchées.
- **Décision : conservés** — mesures réelles, plausibles, informatives (signe fréquent de malignité).
- **Sinon (suppression) :** −30 % de données, surtout des cancers ; modèle incapable de traiter les cas extrêmes ; résultats artificiellement bons.
- **Alternatives :** winsorizing, transformation log, `RobustScaler`.

### 12. Les graphiques de comparaison
- **Boxplot :** boîte Q1-Q3, médiane, moustaches à 1,5 IQR, points = outliers. Les boîtes des malins sont au-dessus et se recouvrent peu avec celles des bénins → variables discriminantes.
- **Carte de chaleur :** couleur = valeur de r ; diagonale = 1 ; blocs rouges = groupes de variables redondantes.
- **Barres de corrélation avec la cible :** classement des variables les plus liées au diagnostic.

### 13. L'intérêt de l'EDA
- Comprendre les données **avant** de modéliser et **justifier chaque traitement** au lieu de l'appliquer « par habitude ».
- Détecter les problèmes (échelles, redondance, déséquilibre) et anticiper les performances (classes presque séparables → un modèle linéaire a ses chances).
- L'EDA est **descriptive** : elle n'apprend aucun paramètre du modèle, donc pas de fuite de données.

### 14. Le lien entre l'EDA et les étapes suivantes

| Constat de l'EDA | Décision prise ensuite | Étape |
|---|---|---|
| Classes 63 / 37 % | `stratify=y`, rappel et matrice de confusion | Séparation, évaluation |
| Échelles × 13 000 | `StandardScaler` (fit sur train) | Préparation |
| Outliers réels et informatifs | Conservés | Préparation |
| 21 paires très corrélées | PCA à 95 % de variance → 10 composantes | Réduction de dimension |
| Variables très discriminantes, classes presque séparables | Un Perceptron (modèle linéaire) est pertinent | Modélisation |

### Mini-fiche pour l'oral de Romain
- « 569 tumeurs, 30 mesures, 357 bénignes et 212 malignes. »
- « Deux colonnes supprimées : une colonne vide due à une virgule finale, et l'identifiant. Zéro manquant, zéro doublon, zéro ligne perdue. »
- « Les tumeurs malignes sont plus grosses et plus irrégulières ; les variables sont sur des échelles très différentes et très redondantes. »
- « Donc : stratifier et regarder le rappel, standardiser, garder les outliers, faire une PCA. »

---
## Partie de Dehlia — diapositives 11 à 14

### Diapositive 11 — Préparation sans fuite et réduction de dimensionnalité (PCA)

**Intervenant :** Dehlia · **Durée :** 2 min

#### 1. Objectif
Expliquer la séparation train/test, la standardisation et la PCA, sans fuite de données.

#### 2. Explications complètes
- train_test_split(X, y, test_size=0.20, stratify=y, random_state=42) → X_train (455 × 30), X_test (114 × 30) ; test : 72 B et 42 M ; proportion de malins 37,4 % (train) et 36,8 % (test).
- StandardScaler : x' = (x − μ_train) / σ_train. fit_transform sur le train, transform sur le test. Après transformation : moyenne 0 et écart-type 1 sur le train ; moyennes du test proches de 0 mais non nulles (−0,05 ; −0,15 ; −0,05 pour les trois premières variables), preuve qu'il n'y a pas eu de réajustement.
- PCA(n_components=0.95, svd_solver='full') : fit sur X_train_scaled, transform sur X_test_scaled. 10 composantes ; variance par composante : 44,6 ; 18,5 ; 9,6 ; 6,6 ; 5,6 ; 4,0 ; 2,2 ; 1,6 ; 1,3 ; 1,2 % → 95,21 %.
- Chaque composante est une combinaison linéaire : PCk = ak,1·x1 + … + ak,30·x30. Les composantes sont orthogonales (non corrélées).
- Fuite de données (data leakage) : utiliser une information du test pendant l'apprentissage, par exemple standardiser avant la séparation. Le score de test devient trop optimiste.
- La PCA est non supervisée : elle n'utilise pas y. Maximiser la variance n'assure pas la meilleure séparation des classes (ce serait le rôle de la LDA), mais ici PC1 sépare déjà bien B et M.

#### 3. Script à prononcer
> Merci Romain. Avant d'entraîner le modèle, nous avons préparé les données en respectant une règle essentielle : ne jamais apprendre quoi que ce soit à partir des données de test.
>
> Première étape : nous séparons les données en 80 % pour l'entraînement, soit 455 tumeurs, et 20 % pour le test, soit 114 tumeurs. La séparation est stratifiée : on garde environ 37 % de malins dans les deux parties.
>
> Deuxième étape : la standardisation. Chaque variable est centrée et réduite avec la moyenne et l'écart-type calculés sur le train seulement, puis le test est transformé avec ces mêmes valeurs.
>
> Troisième étape : la PCA, ou analyse en composantes principales. Elle crée de nouveaux axes qui combinent les 30 variables corrélées. Nous lui demandons de garder le minimum de composantes qui conservent 95 % de la variance : elle en retient 10, qui conservent 95,21 % de l'information.
>
> La courbe de gauche montre la variance cumulée : elle monte vite puis s'aplatit, la première composante seule explique 45 %. Le graphique de droite projette les tumeurs sur les deux premières composantes : bénins et malins forment deux nuages bien séparés, avec une petite zone de recouvrement.

#### 4. Raisonnement technique
La séparation train/test vient AVANT tout apprentissage pour garantir une évaluation honnête. La standardisation précède la PCA, car la PCA est sensible à l'échelle. Le seuil de 95 % évite un choix arbitraire du nombre de composantes.

#### 5. Code correspondant
- notebook.ipynb : Partie 7 (§ 7.1 séparation, § 7.2 standardisation) et Partie 8 (PCA, § 8.1 courbe, § 8.2 plan PC1/PC2).
- Variables : X_train, X_test, y_train, y_test, scaler, X_train_scaled, X_test_scaled, pca, X_train_pca (455 × 10), X_test_pca (114 × 10), pca_full (pour la courbe), cum.
- Méthodes : train_test_split, StandardScaler().fit_transform / .transform, PCA(n_components=0.95).fit_transform / .transform, pca.explained_variance_ratio_, pca.n_components_.

#### 6. Graphiques et visuels
- Variance cumulée (figures/10_pca_variance.png) : axe x = nombre de composantes, axe y = part de variance cumulée ; pointillé gris = seuil 95 % ; trait rouge = 10 composantes.
- Plan PC1 / PC2 (figures/11_pca_2d.png) : chaque point est une tumeur d'entraînement ; bleu = bénin, rouge = malin. La séparation se fait surtout le long de PC1 (45 % de la variance).

#### 7. Formules importantes
- `x' = (x − μ_train) / σ_train`
- `PCk = ak,1 x1 + ak,2 x2 + … + ak,30 x30`
- `Variance conservée = Σ des 10 premiers ratios = 95,21 %`

#### 8-9. Questions pièges et réponses argumentées
**Q1. Qu'est-ce qu'une fuite de données et comment l'avez-vous évitée ?**

C'est lorsque des informations du jeu de test influencent l'apprentissage. Par exemple, standardiser avant de séparer utiliserait la moyenne des tumeurs de test. Nous l'avons évitée en séparant d'abord, puis en appelant fit uniquement sur le train (scaler, PCA, Perceptron) et seulement transform ou predict sur le test.

**Q2. Pourquoi standardiser avant la PCA ?**

Parce que la PCA cherche les directions de variance maximale. Sans standardisation, area (variance de l'ordre de 120 000) aurait une variance des millions de fois plus grande que smoothness, et la première composante serait presque uniquement « la surface ». La standardisation donne à chaque variable une variance de 1, donc un poids égal au départ.

**Q3. Pourquoi 95 % de variance et pas 2 composantes ?**

95 % est un seuil classique qui garde l'essentiel de l'information en éliminant le bruit des petites composantes. Deux composantes ne conservent que 63 % de la variance : suffisant pour visualiser, mais on perdrait de l'information utile. Le seuil pourrait être optimisé par validation croisée sur le train.

**Q4. La PCA améliore-t-elle forcément le modèle ?**

Non. Elle réduit la redondance et le nombre de poids (10 au lieu de 30), mais elle maximise la variance, pas la séparation des classes, et elle rend les poids moins interprétables. Nous ne l'avons pas comparée à un modèle sans PCA ; c'est une piste d'amélioration à tester par validation croisée.

**Q5. Que fait stratify=y ?**

Il garantit que la proportion de chaque classe est la même dans le train et le test : 37,4 % et 36,8 % de malins. Sans stratification, le hasard pourrait mettre peu de malins dans le test, rendant le rappel très instable.

**Q6. Pourquoi random_state=42 ?**

Pour la reproductibilité : la séparation, et donc tous les résultats, sont identiques à chaque exécution. 42 est une valeur conventionnelle, n'importe quel entier fonctionne. Avec une autre valeur, les scores varieraient un peu : c'est pourquoi la validation croisée est une piste d'amélioration.

#### 10. Transition
« Les données sont prêtes : 10 composantes par tumeur. Nous pouvons entraîner notre Perceptron. »

### Diapositive 12 — Modélisation avec notre Perceptron

**Intervenant :** Dehlia · **Durée :** 2 min

#### 1. Objectif
Présenter notre classe Python, sa validation préalable et l'entraînement sur Wisconsin.

#### 2. Explications complètes
- __init__(learning_rate=0.01, epochs=500, random_state=42) : contrôle des paramètres ; attributs weights = None, bias = 0.0, errors_history = [].
- activation(z) : np.where(z >= 0, 1, 0), méthode statique (n'utilise pas self).
- fit(X, y) : conversion NumPy et vérifications (2D, y ∈ {0, 1}, pas de NaN) ; poids initialisés à zéro (np.zeros) ; pour chaque epoch : ordre aléatoire (rng.permutation), z = np.dot(X[i], w) + b, prédiction, erreur = y − ŷ, correction si erreur ≠ 0 ; arrêt anticipé si 0 erreur ; retourne self.
- predict(X) : z = X @ w + b pour toutes les lignes d'un coup (produit matriciel), puis activation.
- Résultats d'entraînement : 10 poids + 1 biais ; 500 epochs sur 500 ; 27 erreurs à l'epoch 1 ; ≈ 14,9 erreurs en moyenne sur les 50 dernières ; 18 à la dernière ; accuracy des poids finaux sur le train : 97,80 % (10 erreurs sur 455).
- Pourquoi moins d'erreurs avec les poids finaux (10) que pendant une epoch (≈ 15) ? Pendant une epoch, les poids changent après chaque erreur ; le compte d'erreurs mélange plusieurs versions des poids.
- Avec des poids initialisés à 0, la valeur de learning_rate ne change pas les décisions : tous les poids et le biais sont multipliés par le même facteur.
- Validation préalable : 200 points 2D, 150 train / 50 test, 100 % / 100 %, 28 epochs, poids ≈ [1,31 ; 1,31], biais 0 ; 5 dimensions : 100 % sur 100 points de test ; AND en 7 epochs ; XOR 2/4.

#### 3. Script à prononcer
> Notre modèle est une classe Python que nous avons écrite nous-mêmes, dans le fichier perceptron.py. Elle a quatre éléments : le constructeur, qui stocke les réglages ; la méthode activation, qui applique le seuil ; la méthode fit, qui apprend les poids en corrigeant chaque erreur ; et la méthode predict, qui applique les poids appris à de nouvelles tumeurs sans les modifier.
>
> Avant de l'utiliser sur les vraies données, nous l'avons validée sur des cas dont nous connaissions la réponse : sur des points aléatoires séparés par une droite, il atteint 100 % en 28 epochs, aussi sur des points de test. Il apprend la fonction logique AND, et il échoue sur XOR, exactement comme la théorie le prévoit.
>
> Sur Wisconsin, nous l'entraînons sur les 10 composantes des 455 tumeurs du train, avec un taux d'apprentissage de 0,01 et au maximum 500 epochs.
>
> La courbe montre le nombre d'erreurs à chaque epoch : 27 à la première epoch, puis environ 15 très rapidement, et ensuite le nombre oscille sans jamais atteindre zéro. Cela signifie que les données ne sont pas parfaitement séparables par un hyperplan : corriger une tumeur mal classée en dérègle parfois une autre. Le modèle utilise donc toutes les epochs, et ses poids finaux classent correctement 97,8 % du train.

#### 4. Raisonnement technique
Le modèle est d'abord validé sur des cas dont on connaît la réponse (données aléatoires, AND, XOR) : si un résultat Wisconsin semblait étrange, on saurait que le code lui-même est correct. Les hyperparamètres ne sont pas réglés sur le test.

#### 5. Code correspondant
- perceptron.py : classe Perceptron, méthodes __init__, activation, fit, predict ; attributs weights, bias, errors_history.
- notebook.ipynb : Partie 3 (§ 3.1 à 3.4, tests : X_fake, y_fake, fake_model, X_5d, model_5d, model_and, model_xor) ; Partie 9 (entraînement : model, y_pred, y_pred_train) ; § 9.1 courbe (errors, window, smooth).
- Appel : model = Perceptron(learning_rate=0.01, epochs=500, random_state=42) ; model.fit(X_train_pca, y_train.to_numpy()) ; y_pred = model.predict(X_test_pca).

#### 6. Graphiques et visuels
- Courbe d'apprentissage (figures/12_apprentissage.png) : axe x = epoch (1 à 500), axe y = nombre d'erreurs pendant l'epoch (sur 455). Ligne claire = valeur brute, ligne foncée = moyenne glissante sur 20 epochs. Plateau ≈ 15 : pas de convergence.

#### 7. Formules importantes
- `z = X @ w + b (pour toutes les tumeurs)`
- `w ← w + η (y − ŷ) x`
- `Accuracy train = 445 / 455 = 97,80 %`

#### 8-9. Questions pièges et réponses argumentées
**Q1. Pourquoi le Perceptron ne converge-t-il pas sur Wisconsin ?**

Le théorème de convergence ne s'applique que si les données sont linéairement séparables. Ici, quelques tumeurs bénignes et malignes se chevauchent dans l'espace des 10 composantes, comme on le voit sur le graphique PCA. Aucun hyperplan ne les sépare toutes, donc il reste toujours des erreurs et les poids oscillent. C'est pour cela qu'on fixe un nombre maximal d'epochs.

**Q2. Pourquoi mélanger les données à chaque epoch ?**

Pour que l'ordre du fichier n'influence pas l'apprentissage. Si toutes les tumeurs malignes arrivaient en premier, les poids seraient d'abord poussés dans une seule direction, puis corrigés en sens inverse. Le mélange rend l'apprentissage plus stable. random_state fixe l'ordre pour que les résultats soient reproductibles.

**Q3. Pourquoi initialiser les poids à zéro ?**

Pour le Perceptron c'est simple et sans inconvénient : la règle de correction suffit à faire évoluer les poids dès la première erreur. Dans un réseau multicouche, en revanche, on initialise aléatoirement pour que les neurones d'une même couche n'apprennent pas tous la même chose (problème de symétrie).

**Q4. Comment avez-vous choisi learning_rate = 0,01 et epochs = 500 ?**

Le taux d'apprentissage n'a pas d'effet sur les décisions d'un Perceptron initialisé à zéro ; 0,01 donne simplement des poids de petite taille. 500 epochs est une limite de sécurité largement suffisante : la courbe atteint son plateau en quelques epochs. Nous n'avons pas réglé ces valeurs sur le test, ce qui serait une fuite ; un réglage propre se ferait par validation croisée sur le train.

**Q5. Les poids finaux sont-ils les meilleurs poids rencontrés ?**

Pas forcément : ce sont ceux de la fin de la 500e epoch. Une variante, l'algorithme « pocket », garde en mémoire les poids qui ont fait le moins d'erreurs sur le train. C'est une de nos pistes d'amélioration.

**Q6. À quoi sert la vérification sur des données aléatoires ?**

À tester notre code sur un problème dont on connaît la réponse : si le Perceptron n'atteignait pas 100 % sur des points séparables par une droite, ce serait un bug dans notre code. Le test XOR vérifie aussi que le comportement correspond à la théorie. Ce sont des tests unitaires simples (avec assert).

#### 10. Transition
« Le vrai test, c'est la performance sur les 114 tumeurs qu'il n'a jamais vues. »

### Diapositive 13 — Évaluation des résultats

**Intervenant :** Dehlia · **Durée :** 2 min

#### 1. Objectif
Présenter et interpréter les métriques et la matrice de confusion sur le test.

#### 2. Explications complètes
- Matrice de confusion (lignes = vraie classe, colonnes = prédiction) : TN = 71, FP = 1, FN = 2, TP = 40 ; total 114 (72 B, 42 M).
- Accuracy = (TP + TN) / total = 111 / 114 = 97,37 %.
- Précision (M) = TP / (TP + FP) = 40 / 41 = 97,56 %.
- Rappel ou sensibilité (M) = TP / (TP + FN) = 40 / 42 = 95,24 %.
- F1 = 2 · P · R / (P + R) = 96,39 % (moyenne harmonique : pénalise un déséquilibre entre P et R).
- Spécificité (B) = TN / (TN + FP) = 71 / 72 = 98,61 %.
- Baseline « toujours bénin » : accuracy 72 / 114 = 63,16 %, rappel 0 %.
- Erreurs : FN n° 99 (radius_mean 14,42, z = −0,027) et n° 73 (13,80, z = −0,152) : malins plus petits que la médiane des malins (17,3) ; FP n° 208 (bénin de rayon 13,11, concave points 0,051 contre 0,023 en médiane B, z = +0,025). |z| moyen : 0,068 (erreurs) contre 0,648 (bonnes réponses).
- Fragilité : avec 42 malins au test, une erreur de plus ou de moins change le rappel de 2,4 points.

#### 3. Script à prononcer
> Sur les 114 tumeurs de test, que le modèle n'a jamais vues, notre Perceptron donne 111 bonnes réponses, soit une accuracy de 97,37 %.
>
> La matrice de confusion détaille les réponses : 71 bénins correctement reconnus, 40 malins correctement détectés, 1 faux positif, c'est-à-dire un bénin annoncé malin, et 2 faux négatifs, deux tumeurs malignes annoncées bénignes.
>
> Comme l'accuracy seule peut être trompeuse, nous regardons trois autres métriques sur la classe maligne. La précision, 97,56 % : quand le modèle dit « malin », il a raison 40 fois sur 41. Le rappel, 95,24 % : il détecte 40 malins sur 42. Le F1-score, qui combine les deux : 96,39 %.
>
> Pour comparer, une stratégie naïve qui répond toujours « bénin » obtiendrait 63 % d'accuracy, mais un rappel de 0 % : elle ne détecterait aucun cancer.
>
> Enfin, nous avons analysé les erreurs : ce sont des cas limites, par exemple des tumeurs malignes de petite taille. Leur score z est très proche de zéro, en moyenne 0,07 contre 0,65 pour les bonnes réponses : elles sont juste à côté de la frontière.

#### 4. Raisonnement technique
Plusieurs métriques sont nécessaires car les classes sont déséquilibrées et les erreurs n'ont pas le même coût. La comparaison avec une stratégie naïve donne un point de référence ; l'analyse des erreurs relie les résultats à la frontière linéaire.

#### 5. Code correspondant
- notebook.ipynb : Partie 10 (métriques), § 10.1 matrice de confusion (figure 13), § 10.2 stratégie naïve, § 10.3 analyse des erreurs, § 10.4 récapitulatif des chiffres.
- Variables : cm, tn, fp, fn, tp, accuracy, precision, recall, f1, specificity, baseline_pred, z_test, errors_df, wrong, summary.
- Méthodes : confusion_matrix(y_test, y_pred, labels=[0, 1]), accuracy_score, precision_score, recall_score, f1_score, classification_report (scikit-learn sert uniquement à mesurer).

#### 6. Graphiques et visuels
- Matrice de confusion (figures/13_matrice_confusion.png) : la diagonale (71 et 40) = bonnes réponses ; en bas à gauche, FN = 2 (cancers manqués, l'erreur la plus grave) ; en haut à droite, FP = 1 (fausse alerte).

#### 7. Formules importantes
- `Accuracy = (TP + TN) / (TP + TN + FP + FN) = 111/114`
- `Précision = TP / (TP + FP) = 40/41`
- `Rappel = TP / (TP + FN) = 40/42`
- `F1 = 2 × Précision × Rappel / (Précision + Rappel)`
- `Spécificité = TN / (TN + FP) = 71/72`

#### 8-9. Questions pièges et réponses argumentées
**Q1. Pourquoi le rappel est-il plus important que la précision ici ?**

Parce que les deux erreurs n'ont pas le même coût. Un faux négatif est un cancer non détecté : le patient ne serait pas traité à temps. Un faux positif est une fausse alerte : elle entraîne un examen complémentaire, désagréable mais sans danger. On préfère donc maximiser le rappel, quitte à accepter un peu plus de faux positifs.

**Q2. Pourquoi l'accuracy ne suffit-elle pas ?**

Parce que les classes sont déséquilibrées : répondre toujours « bénin » donne 63 % d'accuracy sans détecter aucun cancer. L'accuracy mélange les deux types d'erreurs. La matrice de confusion, la précision et le rappel montrent quel type d'erreur le modèle commet.

**Q3. Pourquoi utiliser la moyenne harmonique pour le F1 ?**

La moyenne harmonique est tirée vers la plus petite valeur. Un modèle avec une précision de 100 % et un rappel de 10 % aurait une moyenne arithmétique de 55 % mais un F1 de 18 % : le F1 refuse de récompenser un modèle très déséquilibré.

**Q4. Comment réduire les faux négatifs ?**

En déplaçant la frontière : par exemple prédire « malin » dès que z ≥ −0,2 au lieu de z ≥ 0. On détecterait davantage de malins au prix de plus de fausses alertes. Avec un modèle probabiliste comme la régression logistique, on choisirait un seuil de probabilité adapté au coût des erreurs, réglé sur des données de validation et pas sur le test.

**Q5. Vos 97 % sont-ils fiables ?**

Ils sont honnêtes, car le test n'a jamais servi à l'apprentissage, mais incertains : ils reposent sur une seule séparation de 114 tumeurs. Une validation croisée stratifiée donnerait une moyenne et un écart-type plus fiables. Les résultats sont cohérents avec la littérature, où les modèles linéaires obtiennent environ 95 à 98 % sur ce dataset.

**Q6. Pourquoi les erreurs ont-elles un score z proche de 0 ?**

z mesure de quel côté de la frontière, et à quelle distance relative, se trouve une tumeur. Les erreurs ont |z| ≈ 0,07 contre 0,65 en moyenne pour les bonnes réponses : ce sont des cas ambigus situés dans la zone de recouvrement entre bénins et malins, qu'aucune frontière linéaire ne peut classer parfaitement.

#### 10. Transition
« Ces résultats sont bons, mais que valent-ils vraiment ? C'est ce que nous discutons en conclusion. »

### Diapositive 14 — Conclusion : efficacité du Perceptron et solutions

**Intervenant :** Dehlia · **Durée :** 1 min 30

#### 1. Objectif
Conclure sur l'efficacité du Perceptron, ses limites et les solutions additionnelles.

#### 2. Explications complètes
- Efficacité : accuracy 97,37 %, rappel 95,24 %, précision 97,56 %, F1 96,39 %, contre 63,16 % / 0 % pour la baseline.
- Limites mesurées : 2 FN, 1 FP, non-convergence (≈ 15 erreurs par epoch), un seul split, pas de probabilité, PCA peu interprétable.
- Solutions proposées, non implémentées (conformément au sujet) : validation croisée stratifiée (StratifiedKFold) ; réglage des hyperparamètres sur une validation ; pocket algorithm ; régression logistique avec seuil ajusté ; SVM, forêt aléatoire, MLP ; validation externe.
- Perceptron multicouche (MLP) : couches cachées + activations non linéaires (ReLU, sigmoïde) + rétropropagation du gradient ; capable de frontières non linéaires (résout XOR).

#### 3. Script à prononcer
> Pour conclure : oui, le Perceptron est efficace sur ce problème. Un seul neurone, codé par nous en moins de cent lignes, classe correctement 97,4 % des tumeurs de test et détecte 40 cancers sur 42. Cela montre qu'après standardisation et PCA, les deux classes sont presque linéairement séparables, comme l'analyse exploratoire le laissait prévoir.
>
> Mais il a des limites. Sa frontière est uniquement linéaire, donc les cas ambigus restent mal classés. Il ne converge pas, et ses poids dépendent de l'arrêt à 500 epochs. Il ne donne pas de probabilité, ce qui serait essentiel en médecine. Notre évaluation repose sur une seule séparation de 114 tumeurs. Et deux cancers manqués, c'est inacceptable pour un usage clinique.
>
> Comme solutions additionnelles, nous proposons : une validation croisée stratifiée pour fiabiliser l'estimation ; l'algorithme pocket, qui garde les meilleurs poids rencontrés ; une régression logistique, pour obtenir des probabilités et ajuster le seuil afin de réduire les faux négatifs ; des modèles non linéaires comme le SVM ou le Perceptron multicouche ; et une validation sur des données externes plus récentes.
>
> Le Perceptron reste la brique de base des réseaux de neurones : ses limites expliquent justement l'invention des réseaux multicouches, puis du Deep Learning.

#### 4. Raisonnement technique
La conclusion relie chaque limite à une mesure du notebook et chaque solution à une limite. Les solutions sont proposées sans être implémentées, comme le demande le sujet.

#### 5. Code correspondant
- notebook.ipynb : Partie 11 « Interprétation, limites et pistes d'amélioration » et « Sources ».
- README.md et GUIDE_COMPLET_PROJET.md : résumé des résultats et des limites.

#### 6. Graphiques et visuels
- Trois colonnes : ce qui fonctionne, limites, solutions additionnelles.

#### 7. Formules importantes
- `Régression logistique : p = σ(z) = 1 / (1 + e^(−z)), prédire M si p ≥ seuil`

#### 8-9. Questions pièges et réponses argumentées
**Q1. Quel modèle recommanderiez-vous à la place ?**

Une régression logistique en premier : elle reste linéaire et interprétable comme le Perceptron, mais donne une probabilité et converge toujours, car elle minimise une fonction de coût convexe. On pourrait ajuster le seuil pour maximiser le rappel. Ensuite, comparer avec un SVM ou un MLP par validation croisée.

**Q2. Qu'est-ce que la validation croisée ?**

On découpe les données d'entraînement en k parties (par exemple 5), on entraîne sur 4 et on évalue sur la 5e, puis on recommence en changeant la partie d'évaluation. On obtient 5 scores, donc une moyenne et un écart-type : une estimation plus fiable qu'un seul découpage. « Stratifiée » signifie que chaque partie garde la proportion B/M.

**Q3. Comment un Perceptron multicouche dépasse-t-il les limites du Perceptron ?**

Il empile des neurones en couches avec des activations non linéaires. Chaque couche crée de nouvelles représentations, et la combinaison de plusieurs frontières linéaires permet des frontières courbes. Par exemple, deux neurones cachés suffisent à résoudre XOR. On l'entraîne par rétropropagation du gradient, ce qui exige des activations dérivables.

**Q4. Pourquoi ne pas avoir implémenté ces améliorations ?**

Le sujet demande de les proposer sans les implémenter, et notre priorité était de livrer un projet simple, entièrement compris et défendable. Chaque piste est justifiée par une limite mesurée dans le notebook.

**Q5. Quelle est la principale leçon du projet ?**

Qu'un modèle simple peut être très performant si les données sont bien comprises et bien préparées, et qu'un bon score ne suffit pas : il faut choisir les bonnes métriques, éviter les fuites de données et connaître les limites du modèle avant de tirer des conclusions.

#### 10. Transition
« Merci pour votre attention, nous sommes prêts à répondre à vos questions. »

---
## Diapositive de clôture et questions

### Diapositive 15 — Merci beaucoup ! (questions)

**Intervenant :** Axel, Romain et Dehlia (questions) · **Durée :** Questions

#### 1. Objectif
Clore la présentation et organiser la séance de questions.

#### 2. Explications complètes
- Chiffres à connaître par cœur : 569 tumeurs ; 30 variables ; 357 B / 212 M ; 455 train / 114 test ; 10 composantes = 95,21 % ; accuracy 97,37 % ; précision 97,56 % ; rappel 95,24 % ; F1 96,39 % ; TN 71, FP 1, FN 2, TP 40.
- Pipeline en une phrase : données brutes → contrôle qualité → nettoyage → EDA → split stratifié → standardisation (fit train) → PCA 95 % (fit train) → Perceptron (fit train) → prédiction et métriques sur le test.

#### 3. Script à prononcer
> Merci beaucoup pour votre attention. Nous sommes à votre disposition pour répondre à vos questions.
>
> Organisation : la personne qui a présenté la partie concernée répond en premier ; les autres complètent si besoin. Questions sur la théorie, le ML/DL et le code de la classe : Axel. Données, nettoyage et EDA : Romain. PCA, entraînement, métriques et conclusion : Dehlia.

#### 4. Raisonnement technique
Préparer la répartition des réponses évite les hésitations : chacun répond d'abord sur sa partie, mais tout le monde connaît les chiffres clés.

#### 5. Code correspondant
- README.md : installation et exécution ; GUIDE_COMPLET_PROJET.md : fonctionnement de A à Z.

#### 6. Graphiques et visuels
- Diapositive sans graphique de données.

#### 7. Formules importantes
- `z = Σ wᵢxᵢ + b ; ŷ = 1 si z ≥ 0 ; w ← w + η(y − ŷ)x`

#### 8-9. Questions pièges et réponses argumentées
**Q1. Si vous deviez refaire le projet, que changeriez-vous ?**

Nous ajouterions une validation croisée pour fiabiliser les scores, nous comparerions le Perceptron avec et sans PCA, et nous testerions une régression logistique pour obtenir des probabilités et régler le seuil sur le rappel.

**Q2. Qu'avez-vous appris en codant le Perceptron vous-mêmes ?**

Que l'apprentissage n'est qu'une boucle de corrections très simple ; que l'ordre des données, l'échelle des variables et la séparabilité changent tout ; et pourquoi la non-linéarité et les couches multiples ont été nécessaires pour aller plus loin.

**Q3. Votre projet est-il reproductible ?**

Oui : random_state=42 pour la séparation et pour le mélange du Perceptron, un requirements.txt pour les versions, et le notebook s'exécute entièrement depuis un noyau redémarré avec les mêmes résultats.

#### 10. Transition
Fin de la présentation : place aux questions.

---
## Questions transversales (pour les trois)

Chacun doit pouvoir répondre à ces questions, quelle que soit sa partie.

**1. Expliquez tout le pipeline en une minute.**

On charge le CSV, on contrôle sa qualité, on supprime la colonne vide et l'identifiant, on encode la cible. L'EDA montre des classes déséquilibrées, des échelles très différentes, des outliers informatifs et des variables redondantes. On sépare ensuite 80/20 de façon stratifiée, on standardise et on applique une PCA à 95 % en apprenant uniquement sur le train. Notre Perceptron apprend 10 poids et un biais sur 455 tumeurs, puis prédit les 114 tumeurs de test : 97,37 % d'accuracy et 95,24 % de rappel.

**2. Qu'est-ce qui, dans votre code, est fait par vous et qu'est-ce qui vient de bibliothèques ?**

Le modèle (classe Perceptron : somme pondérée, seuil, règle d'apprentissage, boucle d'epochs, prédiction) est entièrement écrit par nous avec NumPy. pandas sert à lire et nettoyer les données, Matplotlib aux graphiques, scikit-learn à la séparation train/test, à la standardisation, à la PCA et au calcul des métriques.

**3. Qu'est-ce que le surapprentissage ? Votre modèle en souffre-t-il ?**

C'est quand un modèle apprend par cœur les données d'entraînement, bruit compris, et généralise mal. Ici, l'accuracy est de 97,80 % sur le train et 97,37 % sur le test : l'écart est minime, donc pas de surapprentissage notable. C'est attendu pour un modèle linéaire avec seulement 11 paramètres.

**4. Pourquoi les résultats sont-ils reproductibles ?**

random_state=42 fixe la séparation train/test et l'ordre de mélange du Perceptron ; les versions des bibliothèques sont listées dans requirements.txt ; le notebook s'exécute de haut en bas depuis un noyau redémarré.

**5. Que changerait un autre random_state ?**

Une autre séparation et un autre ordre de mélange, donc des scores un peu différents (quelques points). C'est la raison pour laquelle nous proposons une validation croisée : moyenne et écart-type sur plusieurs découpages.

**6. Pourquoi ne pas avoir utilisé le Perceptron de scikit-learn ?**

Le sujet demande de développer notre propre classe. Le Perceptron de scikit-learn repose sur la même règle, mais l'utiliser nous aurait empêchés de comprendre et de montrer chaque étape de l'apprentissage.

**7. Que se passerait-il sans standardisation ?**

La surface (valeurs de plusieurs centaines) dominerait la somme pondérée et les corrections de poids ; la PCA serait presque entièrement captée par cette variable. Le modèle apprendrait surtout à partir des unités de mesure, pas de l'information utile.

**8. Comment amélioreriez-vous le rappel ?**

En abaissant le seuil de décision (prédire malin dès que z dépasse une valeur légèrement négative), ou avec un modèle probabiliste dont on règle le seuil sur une validation, au prix de plus de faux positifs, acceptables en dépistage.

---
## Conseils pour l'oral

- **Répéter avec le Mode Présentateur** pour s'habituer à lire les notes sans les réciter mot à mot.
- **Montrer le graphique avant de le commenter** : « sur cette figure, l'axe horizontal représente… ».
- **Donner un chiffre, puis son sens** : « 95,24 % de rappel, c'est-à-dire 40 cancers détectés sur 42 ».
- **Quand on ne sait pas**, relier la question à ce qu'on a mesuré (« nous ne l'avons pas testé, mais notre courbe d'apprentissage montre que… ») plutôt que d'inventer.
- **Transitions** : chaque intervenant annonce le suivant (« Romain va maintenant vous présenter les données »).
- **Démo possible** : ouvrir `notebook.ipynb` dans VS Code et montrer la cellule d'entraînement ou la classe `perceptron.py`.

