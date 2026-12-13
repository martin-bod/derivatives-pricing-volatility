# Digital Options

- **Cash-or-nothing call** : paie `Q` si `S_T > K`, sinon zéro.
- **Cash-or-nothing put** : paie `Q` si `S_T < K`, sinon zéro.
- **Asset-or-nothing call** : paie `S_T` si `S_T > K`.
- **Asset-or-nothing put** : paie `S_T` si `S_T < K`.

Les conventions d'égalité au strike doivent être explicites. Le payoff est
discontinu : delta et gamma deviennent très concentrés près du strike à
l'approche du fixing. Sur le marché, une digital peut être répliquée par un
call spread étroit, mais cette réplication est sensible au smile, au bid-ask,
aux gaps et à la précision du fixing.

À documenter par trade : montant fixe ou quantité d'actif, sens du trigger,
fixing, devise, règle de règlement et source du fixing.

