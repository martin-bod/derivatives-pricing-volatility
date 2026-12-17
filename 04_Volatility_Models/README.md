# 04 — Volatility Models

Neuf cours sur des données réelles (Yahoo Finance, clôture du 11/12/2026) : options
SPY pour les huit premiers, Apple et Nvidia pour le dernier. Ordre de lecture conseillé :

| # | Notebook | Question |
|---|---|---|
| 1 | `Black_Scholes/Implied_Volatility_Surface` | Comment passer de cotations brutes à une surface de volatilité ? |
| 2 | `GARCH/GARCH` | Que disent les rendements passés de la volatilité future ? |
| 3 | `SABR/SABR` | Comment interpoler le smile d'une échéance ? |
| 4 | `Jump_Diffusion_Merton/Merton_Jump_Diffusion` | Quel smile créent les sauts ? |
| 5 | `Stochastic_Volatility_Heston/Heston` | Et une variance aléatoire corrélée au spot ? |
| 6 | `Stochastic_Volatility_Jump_Bates/Bates` | Et les deux ensemble ? |
| 7 | `Local_Volatility_Dupire/Dupire_Local_Volatility` | Quelle diffusion reproduit toutes les vanilles ? |
| 8 | `Local_Stochastic_Volatility/Local_Stochastic_Volatility` | Comment corriger son smile futur ? |
| 9 | `Correlated_Monte_Carlo/Correlated_Monte_Carlo` | Comment utiliser ces modèles sur plusieurs actions (worst-of, best-of) ? |

## Code

- Modèles : `src/quant_research/models/volatility/`
- Données : `src/quant_research/data/providers/yfinance_options.py`
- Monte Carlo corrélé, tous modèles : `src/quant_research/pricing/basket_models.py`
- Tests : `tests/test_volatility_models.py` (Heston, Bates et SABR contre QuantLib),
  `tests/test_basket_models.py` (modèles simulés contre leurs prix de Fourier)
- GUI : `Volatility Models.app` ou `python run_gui_Volatility_Models.py`. L'onglet
  **Model lab** fait bouger les paramètres d'un modèle face au marché ; l'onglet
  **Pricing with the models** compare le prix d'un produit, sur une à trois actions,
  sous six modèles calibrés.

## Données

Les instantanés sont dans `00_Data/raw`, qui n'est pas versionné : les données
Yahoo ne peuvent pas être redistribuées. Après un clonage, choisir une action
dans un onglet de la GUI pour télécharger ses données ou utiliser `LIVE = True` ; les chiffres différeront du cours. Dans chaque notebook d'options,
`LIVE = True` télécharge la chaîne du moment. Yahoo renvoie souvent des bids nuls
hors séance : préférer 15h30-22h, heure de Paris.

Pour passer plus tard à Interactive Brokers, il suffit de produire un DataFrame
avec les colonnes `COLUMNS` de `yfinance_options.py` ; le reste ne change pas.

## Limites

- Taux unique (T-bill 13 semaines) pour toutes les échéances.
- Options américaines ramenées à un équivalent européen par arbre binomial, avec
  un dividende continu.
- Les paramètres calibrés décrivent une seule date.
