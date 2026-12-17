# 02 — Convertible Bonds

Une obligation convertible simple : coupons, conversion anticipée et spread de crédit.
Cette section reste volontairement courte.

| # | Notebook | Question |
|---|---|---|
| 1 | `CB_Pricing/cb_pricing_analysis` | Comment décomposer une convertible en obligation et option ? |
| 2 | `CB_Pricing/cb_binomial_analysis` | Comment tenir compte de la conversion anticipée ? |
| 3 | `CB_Pricing/cb_trinomial_analysis` | Que change un arbre trinomial ? |
| 4 | `CB_Pricing/cb_pde_analysis` | Comment résoudre le même problème par différences finies ? |
| 5 | `CB_Pricing/cb_model_comparison_analysis` | Les méthodes donnent-elles le même prix ? |

## Code

- Moteurs : `src/quant_research/pricing/convertible_bonds/`
- Couverture et P&L : `src/quant_research/portfolio/hedging.py` et `pnl_attribution.py`
- GUI : `Convertible Bonds.app` ou `python run_cb_gui.py`

## Limites

Pas de clauses de rappel ni de remboursement au gré du porteur, et un spread de crédit constant.
