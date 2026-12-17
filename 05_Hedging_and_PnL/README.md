# 05 — Hedging and P&L

Deux cours, à lire après les Greeks (`01_Vanilla_Options/03_Greeks`) et, pour le second,
les autocalls (`03_Structured_Products/Autocallables`).

| # | Notebook | Question |
|---|---|---|
| 1 | `Delta_Hedging/Delta_Hedging` | Que reste-t-il quand on couvre le delta d'une option, et d'où vient le P&L ? |
| 2 | `Autocall_Hedging/Autocall_Hedging` | Pourquoi un autocall est-il difficile à couvrir près de sa barrière ? |

## Code

- Options : `src/quant_research/portfolio/option_hedging.py` (`hedge_book` couvre et
  explique le P&L, `rolling_hedge` répète l'opération sur un historique)
- Autocalls : `src/quant_research/portfolio/note_hedging.py`
- Convertibles : `src/quant_research/portfolio/hedging.py` et `pnl_attribution.py`
- Tests : `tests/test_option_hedging.py`
- GUI : `Hedging and PnL.app` ou `python run_gui_Hedging_PnL.py`

## Données

Le premier cours utilise les cours quotidiens de SPY et le VIX (Yahoo Finance), de
décembre 2014 au 11/12/2026. Ces fichiers ne sont pas versionnés : ils sont téléchargés
au premier lancement, et les chiffres peuvent alors différer du cours.

Yahoo ne fournit pas les prix passés des options. La volatilité implicite est donc
**reconstituée** à partir du VIX, multiplié par 0,85. Le résultat du backtest dépend
fortement de ce ratio : le cours le montre.

## Limites

- Volatilité plate : pas de skew dans la couverture.
- Couverture en delta seulement, aux cours de clôture, sans marge ni liquidité.
- L'autocall est couvert sous Black-Scholes, sans spread de l'émetteur.
