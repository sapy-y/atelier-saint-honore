# Projet Datamining : Atelier Saint-Honoré

Projet de fin de module : analyse des clients d'une marque de maroquinerie de luxe

## Comment lancer le code

1. Installer pandas : `pip install pandas`
2. Se placer dans le dossier du projet.
3. Lancer `python preparation.py` : le message « Toutes les vérifications passent »
   doit s'afficher.

Les autres fichiers de code seront ajoutés par les branches suivantes.

## Q1 : D'où vient la baisse du panier moyen ?

Voir les commentaires de `preparation.py` : une phrase par décision de nettoyage.

**H1 – Les directeurs de boutique pensent que la baisse est liée aux touristes.**
Selon les directeurs de boutique, la baisse du panier vient principalement des touristes, c'est-à-dire des clients qui habitent dans un autre pays que celui où se trouve la boutique.
Leur explication est assez simple : les touristes viennent souvent faire des achats ponctuels, par exemple pour acheter des cadeaux, et ne reviennent pas forcément pour effectuer d'autres achats.
Pour vérifier cette idée, je vais comparer le rapport_prochain des touristes avec celui des clients locaux. Je regarderai ensuite si les résultats changent selon le canal d'achat.

**H2 – L'équipe digitale pense que la baisse vient des achats en ligne.**
Pour l'équipe digitale, ce sont surtout les achats sur Internet qui expliquent la baisse du panier.
L'idée est que les clients qui achètent en ligne ont tendance à faire des achats plus rapides et parfois moins importants que ceux qui se rendent directement en boutique, où ils peuvent bénéficier des conseils des vendeurs.
Pour vérifier cette hypothèse, je vais comparer le rapport_prochain des clients qui achètent en boutique, en ligne ou sur les deux canaux. Je regarderai également si le fait d'être touriste ou local peut avoir une influence sur les résultats.
**Méthode.** 
J'ai comparé la médiane du rapport_prochain (prochain achat divisé par le panier habituel) entre les groupes, car 77 % des clients sont sous 1 et le simple « recule oui/non » les distingue peu. J'ai vérifié la taille des groupes : 151 locaux et 549 touristes, 404 clients en boutique, 157 en ligne et 139 en mixte.

**Qui a raison ?**
 Aucun des deux. Les touristes (médiane 0,767) et les locaux (0,776) se comportent presque pareil, et les canaux aussi : boutique 0,771, en ligne 0,762, mixte 0,767.

**Où le panier recule-t-il vraiment ?** 
Chez 538 clients sur 700 (77 %). Le seul groupe qui ne recule pas est celui de la carte or : 38 clients sur 101 reculent (37,6 %), contre 500 sur 599 (83,5 %) sans carte or.

**Où agir en priorité ?** 
Pas sur les touristes ni sur le web. Je penses qu'on devrait se tourner sur ce que fait le programme de la carte or pour les 599 autres clients. C'est une piste à tester : on voit un lien avec la carte, pas une cause.

## Q2 : Le montant cumulé est-il un bon indicateur ?

**Méthode.** 
Le sujet ne dit pas ce qu'est un bon client. Pour moi, c'est un client qui revient dans les 6 mois. J'ai comparé le montant des clients revenus et non revenus, puis j'ai coupé les clients en 4 groupes de 175 selon leur montant, pour voir si le taux de retour monte avec le montant. J'ai refait la même chose avec le nombre d'achats, le panier moyen et l'ancienneté.

**Ce que mesure le montant.**
 Le montant, c'est le nombre d'achats multiplié par le panier moyen : il mélange donc deux informations. Les clients qui reviennent ont un montant plus élevé (médiane de 6 297 € contre 4 601 €). Le taux de retour passe de 26 % dans le groupe au montant le plus bas à 55 % dans le groupe au montant le plus haut.

**Combien de clients sont mal classés.** 
Dans les deux groupes extrêmes (350 clients), 124 sont mal classés, soit 35 % : 78 clients à gros montant ne sont pas revenus, et 46 clients à petit montant sont revenus. Au hasard, il y en aurait 175. Le montant fait donc mieux que le hasard, mais il se trompe encore une fois sur trois.

**Que recommander ?** 
Aucune autre colonne ne fait mieux : l'écart de taux de retour entre le groupe le plus haut et le plus bas est de 0,29 pour le montant, contre 0,23 pour le nombre d'achats, 0,21 pour le panier et 0,17 pour l'ancienneté. Je recommande de garder le montant comme repère, mais de ne pas décider avec lui seul, et d'utiliser plusieurs colonnes ensemble pour repérer les départs (Q5).
## Q3 : Montant du prochain achat

## Q4 : Sur quels profils l'estimation est-elle fiable ?

## Q5 : Repérer les départs

## Q6 : 40 appels par boutique et par mois

## Q7 : Combien de types de clients ?

## Q8 : Quel traitement pour chaque groupe ?

## Q9 : Achats atypiques

## Synthèse
