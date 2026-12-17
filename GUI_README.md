# Option Pricing GUI

Une interface graphique pour tarifer les options européennes et américaines en utilisant cinq modèles de tarification : Black-Scholes, Binomial, Trinomial, Monte Carlo (Longstaff-Schwartz) et PDE (différences finies Crank-Nicolson).

## Installation

```bash
# Depuis le répertoire racine du projet
python -m pip install -e .
```

## Lancement

```bash
python run_gui_Vanilla_Options.py
```

Ou directement :

```bash
python -m quant_research.gui.option_pricing_gui
```

## Fonctionnalités

### Onglet 1 : Single Model Pricing
- **Tarification avec un seul modèle** : Choisis le modèle (BS, Binomial, Trinomial, Monte Carlo, PDE)
- **Entrée de paramètres** :
  - Spot Price : Prix actuel du sous-jacent
  - Strike Price : Prix d'exercice
  - Maturity : Temps à l'expiration (en années)
  - Risk-Free Rate : Taux sans risque (ex : 0.05 pour 5%)
  - Volatility : Volatilité annualisée (ex : 0.2 pour 20%)
  - Dividend Yield : Rendement en dividendes continu
  - Steps : Nombre d'étapes (arbre binomial/trinomial, pas de temps Monte Carlo, résolution de la grille PDE)
  - MC Paths : Nombre de chemins simulés (Monte Carlo uniquement)
  
- **Options** :
  - Option Type : Call ou Put
  - Exercise Style : European ou American
  
- **Résultat** : Affichage du prix de l'option avec tous les paramètres utilisés

### Onglet 2 : Model Comparison
- **Comparaison visuelle** des cinq modèles
- **Graphique en barres** montrant les prix de chaque modèle
- **Statistiques de comparaison** :
  - Prix moyen
  - Différence maximale entre modèles
  - Écart de chaque modèle par rapport à Black-Scholes

### Onglet 3 : Convergence Analysis
- **Analyse de convergence** des modèles binomial, trinomial et PDE vers Black-Scholes
- **Deux graphiques** :
  1. Prix en fonction du nombre d'étapes (convergence du prix)
  2. Erreur en fonction du nombre d'étapes (échelle logarithmique)
  
- Montre comment ces modèles convergent vers la solution Black-Scholes
  (Monte Carlo n'y figure pas : sa précision dépend du nombre de chemins simulés,
  pas du nombre d'étapes, donc il ne partage pas cet axe de convergence)

## Modèles implémentés

### Black-Scholes (BS)
- Formule analytique fermée pour options européennes
- **Avantages** : Rapide, précis pour options européennes
- **Limitation** : Européenne uniquement, pas de dividendes discrets

### Binomial Tree (CRR)
- Cox-Ross-Rubinstein binomial tree
- Supporte les options européennes ET américaines
- Plus flexible que Black-Scholes
- Converge vers Black-Scholes avec augmentation des étapes

### Trinomial Tree
- Arbre trinomial (paramétrisation Kamrad-Ritchken, λ=√3) pour options européennes et américaines
- 3 mouvements possibles à chaque étape (up, middle, down)
- Fournit plus de flexibilité qu'un arbre binomial

### Monte Carlo
- Simulation de trajectoires risque-neutres (mouvement brownien géométrique), avec variates antithétiques
- Options européennes : moyenne actualisée des payoffs terminaux
- Options américaines : algorithme Longstaff-Schwartz (régression quadratique sur les chemins dans la monnaie)
- **Particularité** : résultat légèrement bruité (nature statistique de la méthode) ; relancer le calcul donne un prix légèrement différent, ce qui est normal
- Le calcul des Greeks utilise les mêmes tirages aléatoires pour toutes les évaluations bumpées (common random numbers), afin de limiter ce bruit dans les sensibilités affichées

### PDE (Crank-Nicolson)
- Résolution de l'équation de Black-Scholes par différences finies, sur une grille en log-prix
- Schéma implicite-explicite (Crank-Nicolson), inconditionnellement stable
- Options américaines : projection de la solution sur le payoff à chaque pas de temps
- Converge en O(1/n²) avec la finesse de la grille (Steps)

## Exemple d'utilisation

### Tarifier un Call européen
1. Allez à l'onglet "Single Model Pricing"
2. Remplissez :
   - Spot Price: 100
   - Strike Price: 105
   - Maturity: 0.25 (3 mois)
   - Risk-Free Rate: 0.05
   - Volatility: 0.25
3. Sélectionnez Option Type: "call"
4. Sélectionnez Pricing Model: "Black-Scholes"
5. Cliquez "Calculate Price"

### Comparer les modèles
1. Allez à l'onglet "Model Comparison"
2. Remplissez les mêmes paramètres
3. Cliquez "Compare Models"
4. Observez les différences entre les cinq modèles

### Analyser la convergence
1. Allez à l'onglet "Convergence Analysis"
2. Définissez les paramètres de base
3. Cliquez "Analyze Convergence"
4. Observez comment binomial et trinomial convergent vers BS

## Conventions des Greeks

Dans le code (utilisé pour le debug) :
- **Delta** : Changement de prix pour +1 unité de spot
- **Gamma** : Deuxième dérivée du prix par rapport au spot
- **Vega** : Changement de prix pour volatilité +1.00 (100%)
- **Rho** : Changement de prix pour taux +1.00 (100%)
- **Theta** : Décroissance temporelle par an
- **CS01** : Changement de prix pour credit spread +1 basis point

## Notes importantes

1. **Options américaines** : Tous les modèles sauf Black-Scholes les supportent (Binomial, Trinomial, Monte Carlo via Longstaff-Schwartz, PDE via projection sur le payoff).

2. **Nombre d'étapes** : Plus le nombre d'étapes est élevé, plus le calcul est précis mais plus lent. 100-500 étapes est généralement suffisant pour les arbres/PDE ; pour Monte Carlo, c'est surtout le nombre de chemins (MC Paths) qui gouverne la précision.

3. **Convergence** : Les modèles basés sur une discrétisation (Binomial, Trinomial, PDE) convergent tous vers le même prix avec plus d'étapes, mais à des taux différents. Monte Carlo converge statistiquement avec plus de chemins (en 1/√n).

4. **Volatilité** : C'est le paramètre le plus sensible. Les petits changements produisent des prix très différents.

## Dépannage

**Le GUI ne se lance pas**
```bash
# Vérifiez que le package est installé
python -c "from quant_research.gui.option_pricing_gui import OptionPricingGUI"
```

**Erreur "Invalid input"**
- Assurez-vous que tous les paramètres sont des nombres valides
- Spot et Strike doivent être strictement positifs
- Maturity doit être positif

**Les prix semblent incorrects**
- Vérifiez que la volatilité est en décimal (0.2 = 20%, pas 20)
- Vérifiez que les taux sont en décimal (0.05 = 5%, pas 5)
- Augmentez le nombre d'étapes pour plus de précision
