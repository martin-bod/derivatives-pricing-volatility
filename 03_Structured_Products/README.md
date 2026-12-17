# 03 — Structured Products & Exotics

Bibliothèque pédagogique de produits exotiques, organisée autour de leur
**term sheet**, de leur payoff, de leurs sensibilités, de leur réplication et
des risques de marché. Les conventions exactes dépendent toujours des
conditions définitives du produit.

## Catalogue

| Famille | Produit | Payoff / condition centrale | Risques à suivre |
|---|---|---|---|
| Barrier options | Up-and-out / down-and-out | L'option vanilla disparaît si la barrière est touchée | Gap, fréquence de monitoring, volatilité, risque de barrière |
| Barrier options | Up-and-in / down-and-in | L'option vanilla n'existe que si la barrière est touchée | Probabilité de toucher, skew, volatilité de corridor |
| Barrier options | Knock-in put de reverse convertible | Protection conditionnelle; livraison/perte liée au sous-jacent si la barrière est franchie et le sous-jacent finit sous le strike | Gap risk, dividendes, skew, crédit émetteur |
| Digital / binary | Cash-or-nothing | Montant fixe si le fixing finit au-dessus ou en dessous du strike | Risque de saut au strike, volatilité locale, fixing |
| Digital / binary | Asset-or-nothing | Livraison du sous-jacent si la condition est satisfaite | Delta concentré autour du strike, gap risk |
| Binary structures | Digital coupon / contingent coupon | Coupon fixe payé si une condition de niveau est satisfaite | Barrière, calendrier d'observation, risque de crédit |
| Binary structures | Coupon conditionnel avec autocall | Coupon conditionnel et remboursement anticipé à des dates définies | Path-dependence, corrélation, gap, risque émetteur |
| Multi-assets exotics | Worst-of / best-of | Payoff dépendant du pire ou du meilleur rendement relatif du panier | Corrélation, dispersion, skew par nom, concentration |
| Multi-assets exotics | Worst-of autocallable | Coupons/barrières et remboursement dépendent du pire sous-jacent | Corrélation de baisse, mémoire des coupons, autocall, crédit |
| Multi-assets exotics | Basket option | Payoff sur une moyenne pondérée des actifs | Corrélations, pondérations, dividendes, rebalancement |

## Structure type d'une fiche produit

Pour chaque trade, consigner : sous-jacent(s), devise, nominal, strike(s),
niveau(x) de barrière et type (in/out, up/down), dates de fixing/observation,
monitoring continu ou discret, coupon et mémoire éventuelle, règle d'autocall,
mode de remboursement, source des fixings, calendrier, frais, émetteur et
risques de crédit. Distinguer le payoff contractuel du prix secondaire et de la
valeur théorique.

## Chemin d'étude

1. Dessiner le payoff à maturité et lister séparément les événements en cours
   de vie (touches de barrière, coupons, autocall).
2. Répliquer avec vanilles/digitals lorsque la décomposition est exacte.
3. Identifier les paramètres non observables directement : monitoring,
   corrélation, skew, dividendes et funding.
4. Choisir une méthode adaptée : formule fermée pour certains digitals et
   barrières simples, arbre/PDE pour barrières simples, Monte Carlo pour
   produits path-dependent ou multi-actifs.
5. Contrôler les résultats par limites (barrière très loin, corrélation 0/1,
   maturité courte), convergence et scénarios de stress.

Le code de payoff de référence se trouve dans
`src/quant_research/pricing/structured_products.py`. Il calcule des payoffs à
maturité; il ne constitue pas un pricer complet des term sheets ni une
reproduction de produits UBS propriétaires.

## Moteurs de pricing

| Module | Contenu |
|---|---|
| `pricing/barrier_models.py` | Barrières : formule fermée Reiner-Rubinstein, PDE Crank-Nicolson, Monte Carlo avec pont brownien (Black-Scholes, Merton, Heston, volatilité locale), Greeks |
| `pricing/digital_models.py` | Digitales : prix et Greeks analytiques, réplication par call spread, correction de skew |
| `pricing/autocallable_models.py` | Reverse convertibles, Athena, Phoenix (un sous-jacent) : PDE et Monte Carlo, volatilité plate ou locale, Greeks, coupon équitable, probabilités de rappel et de perte |
| `pricing/basket_models.py` | Worst-of et best-of sur plusieurs actions : formule fermée (Stulz, Johnson), Monte Carlo corrélé en volatilité locale, delta, vega et sensibilité à la corrélation |
| `pricing/structured_products.py` | Payoffs contractuels et Monte Carlo simple |

Les trois moteurs de barrière sont comparés entre eux et à QuantLib dans
`tests/test_barrier_models.py`. Seuls les reverse convertibles et autocalls
peuvent être calibrés sur un marché, depuis la GUI.

Unités des moteurs : Vega pour 1,00 de volatilité, Rho pour 1,00 de taux, Theta
par an. La GUI affiche Vega par point de vol, Rho pour 1 % et Theta par jour.

## GUI de pricing et de risque

Double-cliquer sur `Structured Products.app`, ou lancer
`python run_gui_Structured_Products.py` depuis la racine du dépôt. La GUI a un
onglet **Barrier options**, un onglet **Digital options**, un onglet **Reverse
convertibles & autocalls**, un onglet **Worst-of & best-of** et des notes sur
les modèles. L'onglet des autocalls propose dix grandes actions américaines : la
surface de volatilité, les dividendes implicites et le taux viennent alors de
Yahoo Finance (`data/loaders/stock_market.py`). Le spread de l'émetteur reste à
saisir. Les cotations ne sont fiables que pendant la séance américaine
(15h30-22h, heure de Paris) ; sinon, le dernier instantané valide est réutilisé.

L'onglet **Worst-of & best-of** utilise les mêmes actions, par deux ou trois :
options, reverse convertibles et autocalls. La corrélation est celle des
rendements sur un an, modifiable à la main. La GUI des modèles de
volatilité price aussi ces produits sous Heston, Bates, Merton ou LSV.

Exemple d'import :

```python
from quant_research.pricing.structured_products import (
    barrier_option_payoff,
    digital_cash_payoff,
    reverse_convertible_redemption,
    worst_of_call_payoff,
)

digital = digital_cash_payoff(105, 100, 8, option_type="call")
barrier = barrier_option_payoff(
    [100, 94, 102], strike=100, barrier=90, barrier_type="down-and-out"
)
worst_of = worst_of_call_payoff([105, 92], [100, 100], strike_performance=1)
redemption = reverse_convertible_redemption(
    [70, 95], [100, 100], 1000, knock_in_observed=True
)
```

Les payoffs multi-actifs sont exprimés en ratios de niveaux finaux/initials.
Le monitoring de barrière est discret sur les observations fournies.

## Sous-parties

- `Barrier_Options/README.md`
- `Digital_Options/README.md`
- `Reverse_Convertibles/Reverse_Convertibles.ipynb`
- `Autocallables/Autocallables.ipynb`
- `Binary_Structures/README.md`
- `Multi_Asset_Exo/README.md` et `Multi_Asset_Exo/Worst_Of_Best_Of.ipynb`

