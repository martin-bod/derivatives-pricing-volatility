# 04 — Volatility Models

Huit cours sur les mêmes données réelles (options SPY, Yahoo Finance, clôture du
11/12/2026). Ordre de lecture conseillé :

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

## Code

- Modèles : `src/quant_research/models/volatility/`
- Données : `src/quant_research/data/providers/yfinance_options.py`
- Tests : `tests/test_volatility_models.py` (Heston, Bates et SABR contre QuantLib)
- GUI : `Volatility Models.app` ou `python run_gui_Volatility_Models.py`

## Données

Les instantanés sont dans `00_Data/raw`, qui n'est pas versionné : les données
Yahoo ne peuvent pas être redistribuées. Après un clonage, télécharger un ticker
depuis la GUI ou utiliser `LIVE = True` ; les chiffres différeront du cours. Dans chaque notebook d'options,
`LIVE = True` télécharge la chaîne du moment. Yahoo renvoie souvent des bids nuls
hors séance : préférer 15h30-22h, heure de Paris.

Pour passer plus tard à Interactive Brokers, il suffit de produire un DataFrame
avec les colonnes `COLUMNS` de `yfinance_options.py` ; le reste ne change pas.

## Limites

- Taux unique (T-bill 13 semaines) pour toutes les échéances.
- Options américaines ramenées à un équivalent européen par arbre binomial, avec
  un dividende continu.
- Les paramètres calibrés décrivent une seule date.
