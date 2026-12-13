# Multi-Asset Exotics

## Payoffs courants

- **Worst-of / best-of** : minimum ou maximum des performances relatives des
  composants à maturité.
- **Basket** : payoff sur une somme pondérée des performances ou niveaux.
- **Worst-of autocallable** : coupons, autocall et protection dépendent du
  composant le moins performant selon les règles du term sheet.
- **Quanto / composite** : exposition multi-actifs avec traitement explicite
  du change et des conventions de devise.

## Risque de corrélation

La corrélation influe fortement sur les worst-of et les best-of; son effet
dépend de la position et du payoff. Ne pas résumer le risque à une seule
corrélation historique : suivre les corrélations implicites, les corrélations
de baisse, le skew de chaque nom et les changements de composition du panier.

Documenter les composants, pondérations, calendriers et fixings, devise,
dividendes, règles de corporate actions, observation/autocall, barrières et
méthode de génération des chemins corrélés. Les simulations doivent préserver
une matrice de corrélation valide et faire l'objet de stress de corrélation.

