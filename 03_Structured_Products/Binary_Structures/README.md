# Binary Structures

Une structure binaire assemble des paiements conditionnels (digitals) et des
composantes de financement. Catalogue pédagogique :

- **Digital coupon note** : coupon fixe si un fixing satisfait une condition.
- **Coupon conditionnel à mémoire** : coupons non payés conservés et versés si
  une observation future satisfait la règle de mémoire.
- **Autocallable à coupon conditionnel** : remboursement anticipé si le niveau
  d'autocall est satisfait; coupon soumis à sa propre condition.
- **Range accrual** : coupon proportionnel au nombre de jours où le sous-jacent
  reste dans une plage, avec conventions de calendrier à préciser.
- **Binary spread / call spread** : approximation d'un paiement discontinu
  par différence de deux options de strikes proches.

Un term sheet doit séparer les dates d'observation coupon, autocall et barrière,
les niveaux, l'ordre d'application des événements, la mémoire, les règles de
jour ouvré, le nominal et le risque de crédit de l'émetteur. Tester les chemins
qui touchent un seuil exactement, qui franchissent plusieurs seuils le même
jour et qui finissent sous le niveau de protection.

