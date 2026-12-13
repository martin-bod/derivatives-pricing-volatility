# Barrier Options

## Types

- **Up-and-out / down-and-out** : vanilla qui s'éteint au premier franchissement
  de la barrière.
- **Up-and-in / down-and-in** : vanilla activée seulement si la barrière est
  touchée. À mêmes strike, échéance et barrière, in + out = vanilla sous des
  conventions cohérentes.
- **Reverse convertible à barrière** : obligation risquée avec coupon et risque
  de remboursement/livraison conditionnel au niveau final et au franchissement
  de barrière. Ce n'est pas une obligation protégée par le nominal.

## Term sheet et risques

Préciser le sens de la barrière, le niveau, le monitoring (continu ou dates de
fixing), les heures/places de fixing, le rebate, le strike, les dividendes et
les ajustements de marché. Le risque de gap autour de la barrière peut rendre
les couvertures delta instables. Le skew et la volatilité de barrière comptent
autant que la volatilité ATM.

## Réplication / valorisation

Une barrière européenne simple peut être valorisée par formule fermée dans les
cas admissibles; arbre ou PDE permettent d'intégrer l'exercice et des
conventions discrètes; Monte Carlo convient aux barrières discrètes et aux
structures combinées, avec correction de pont pour mieux approcher le
monitoring continu.

