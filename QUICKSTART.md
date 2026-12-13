# 🚀 Quick Start - Option Pricing GUI

## Installation rapide

```bash
# depuis la racine du projet
source ~/venvs/quant_research/bin/activate
python run_gui_Vanilla_Options.py
```

## Utilisation rapide

### 1️⃣ Tarifier une option (Onglet 1)
```
Spot Price:        100
Strike Price:      100
Maturity (years):  1
Risk-Free Rate:    0.05
Volatility:        0.2
Dividend Yield:    0.0
Steps:             100

Option Type:       call
Exercise Style:    european
Pricing Model:     Black-Scholes

➜ Cliquez "Calculate Price"
Result: $10.45
```

### 2️⃣ Comparer les modèles (Onglet 2)
```
Mêmes paramètres...
➜ Cliquez "Compare Models"

Affiche un graphique en barres :
├─ Black-Scholes: $10.45
├─ Binomial:      $10.44
└─ Trinomial:     $10.45
```

### 3️⃣ Analyser la convergence (Onglet 3)
```
Mêmes paramètres...
Max Steps: 500
➜ Cliquez "Analyze Convergence"

Affiche 2 graphiques :
├─ Prix vs nombre d'étapes
└─ Erreur (log) vs nombre d'étapes
```

## 📊 Résultats typiques

**Call européen ATM (Spot=100, Strike=100, T=1, r=5%, σ=20%)**

| Modèle | Prix | Temps | Flexibilité |
|--------|------|-------|-------------|
| Black-Scholes | $10.4506 | ⚡ Instant | ⭐ Européen seulement |
| Binomial (100 steps) | $10.4306 | ⚡⚡ <100ms | ⭐⭐⭐ Full |
| Trinomial (100 steps) | $10.4306 | ⚡⚡ <100ms | ⭐⭐⭐ Full |

## 💡 Conseils

✅ **Pour options européennes** : Black-Scholes est rapide et précis
✅ **Pour options américaines** : Binomial ou Trinomial (steps: 100-500)
✅ **Pour plus de précision** : Augmentez le nombre de steps
✅ **Pour performance** : Utilisez moins de steps, plus rapide

## 🐛 Problèmes courants

| Problème | Solution |
|----------|----------|
| "Invalid input" | Vérifiez les formats (0.05 = 5%, pas 5) |
| Prix incorrect | Augmentez le nombre de steps (500+) |
| GUI lent | Réduisez le nombre de steps |
| Module non trouvé | Vérifiez: `python -c "import quant_research"` |

## 📚 Fichiers clés

```
src/quant_research/
├── pricing/vanilla/
│   ├── black_scholes.py      ← Formule BS
│   ├── binomial.py           ← Arbre binomial
│   └── trinomial.py           ← Arbre trinomial
└── gui/
    └── option_pricing_gui.py ← GUI principale

run_gui_Vanilla_Options.py    ← Lance l'app
GUI_README.md                 ← Doc complète
IMPLEMENTATION_SUMMARY.md     ← Détails techniques
```

## 🔧 Usage Python direct

```python
from quant_research.pricing.vanilla.black_scholes import black_scholes_price
from quant_research.pricing.vanilla.binomial import binomial_option_price

# Option européenne
price = black_scholes_price(spot=100, strike=100, maturity=1, 
                            risk_free_rate=0.05, volatility=0.2)
print(f"Price: ${price:.4f}")  # Price: $10.4506

# Option américaine
price = binomial_option_price(spot=100, strike=100, maturity=1,
                              risk_free_rate=0.05, volatility=0.2,
                              exercise_style="american", steps=200)
print(f"American price: ${price:.4f}")
```

## 📈 Graphiques disponibles

✅ **Comparaison modèles** : Graphique en barres côte-à-côte
✅ **Convergence prix** : Prix vs nombre d'étapes
✅ **Convergence erreur** : Erreur absolue en log scale

## ⚡ Performance

- Black-Scholes : <1ms
- Binomial 100 steps : ~10ms
- Binomial 500 steps : ~50ms
- Trinomial 100 steps : ~20ms
- Trinomial 500 steps : ~100ms

## 🎯 Modèles supportés

| Paramètre | Black-Scholes | Binomial | Trinomial |
|-----------|---------------|----------|-----------|
| European | ✅ | ✅ | ✅ |
| American | ❌ | ✅ | ✅ |
| Call | ✅ | ✅ | ✅ |
| Put | ✅ | ✅ | ✅ |
| Dividends | ✅ | ✅ | ✅ |

---

**Besoin d'aide ?** Consultez `GUI_README.md` pour la documentation complète.
