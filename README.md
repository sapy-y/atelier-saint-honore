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

## Q2 : Le montant cumulé est-il un bon indicateur ?

## Q3 : Montant du prochain achat

Code : `q3_q4.py`, qui demande aussi scikit-learn et matplotlib (`pip install scikit-learn matplotlib`).

**La question.** Pour préparer les invitations à la collection, on veut estimer ce que chaque client dépensera à son prochain achat. On prédit un montant : c'est une régression.

**La méthode.** Une régression linéaire à plusieurs variables, comparée à un kNN, sur le même découpage : 490 clients pour apprendre, 210 mis de côté pour juger. Les deux modèles partent de ce qu'on sait d'un client avant de l'inviter : panier moyen, nombre d'achats, ancienneté, retours, demandes SAV, carte, canal et touriste. Le montant cumulé est laissé de côté, car il répète achats et panier (Q2). Pour le kNN, le nombre de voisins est choisi par validation croisée sur les clients d'apprentissage (k = 7).

**Ce qu'on a vérifié.**
- Les deux références sont largement battues. Donner la moyenne à tout le monde, c'est 1 106 € d'erreur typique. Supposer que le prochain achat vaudra le panier moyen fait encore pire (1 141 €), parce que le prochain achat est presque toujours plus bas que le panier habituel (Q1).
- La régression se trompe de 390 € (R2 = 0,88), le kNN de 572 €.
- En retirant de l'apprentissage les clients atypiques repérés en Q9, la régression ne fait pas mieux : 405 € d'erreur au total, et 433 € au lieu de 385 € sur les atypiques. On les garde, ce sont surtout de gros paniers.

**Conclusion.** On retient la régression : elle est plus précise que le kNN et elle s'explique en euros. À profil égal :
- 100 € de panier habituel en plus donnent 52 € de plus au prochain achat ;
- la carte or vaut 835 € de plus qu'un client sans carte ;
- chaque achat de plus dans l'année ajoute 34 € ;
- chaque retour enlève 89 €, chaque demande SAV 67 € ;
- être touriste ou acheter en ligne ne change presque rien (moins de 50 €).

**Recommandation.** Calculer le montant prédit de chaque client et préparer les invitations en partant des montants les plus hauts. L'erreur typique est de 390 € : un client annoncé à 3 000 € dépensera le plus souvent entre 2 600 et 3 400 €. Ne plus partir du principe que le prochain achat vaudra le panier moyen, car cette idée surestime presque tout le monde. Q4 dit sur quels clients le chiffre est assez sûr pour décider.

## Q4 : Sur quels profils l'estimation est-elle fiable ?

**La question.** Savoir sur quels clients le montant prédit est fiable et sur lesquels il se trompe, pour ne pas inviter quelqu'un sur un chiffre fantaisiste.

**La méthode.** On regarde les erreurs de la régression (montant réel moins montant prédit) sur les 210 clients du test, d'abord sur un graphique, puis profil par profil : canal, touriste, carte, ancienneté, nombre d'achats, niveau du montant prédit et clients atypiques. Pour chaque profil, on compare l'erreur à celle du modèle "moyenne" sur les mêmes clients, et on la rapporte à ce qu'ils dépensent vraiment.

![Résidus de la régression sur le test](q4_residus.png)

**Ce qu'on a vérifié.** Le nuage des erreurs n'a pas de forme : ni entonnoir, ni U. La droite convient, et l'erreur reste autour de 400 € quel que soit le montant prédit. Sur chaque profil, le modèle se trompe 1,5 à 5 fois moins que la moyenne. Seule exception, le quart des clients prédits juste au-dessus de la médiane (1 919 € dépensés en moyenne), où la moyenne fait aussi bien : c'est normal, leur montant est justement proche de la moyenne du fichier.

**Conclusion.** L'erreur étant à peu près la même en euros partout, c'est son poids par rapport au montant qui décide.

| Profil | Montant moyen | Erreur typique | En % du montant |
|---|---|---|---|
| Quart des montants prédits les plus hauts | 3 386 € | 374 € | 11 % |
| 7 achats ou plus dans l'année | 3 334 € | 385 € | 12 % |
| Clients atypiques (Q9) | 2 969 € | 385 € | 13 % |
| Carte or | 2 687 € | 399 € | 15 % |
| Canal, touriste ou local, ancienneté, carte argent ou aucune | 1 473 à 2 361 € | 331 à 524 € | 16 à 22 % |
| Un seul achat dans l'année | 1 612 € | 420 € | 26 % |
| Les deux quarts des montants prédits les plus bas | 1 101 et 1 453 € | 316 et 448 € | 29 et 31 % |

- Fiable : les gros montants, les clients qui achètent souvent, les cartes or et les atypiques. Pour les plus gros clients, le modèle surestime un peu, de moins de 100 €.
- Moins fiable : les petits montants (sous 1 550 €, l'erreur pèse près de 30 % du montant) et les clients à un seul achat, dont le panier moyen ne repose que sur un ticket.
- Les clients de 6 à 12 mois d'ancienneté ont la plus grosse erreur en euros (524 €), mais dans le sens prudent : ils dépensent en moyenne 160 € de plus que prévu.
- Le canal et le fait d'être touriste ne changent pas la fiabilité. La carte "inconnue" ne compte que 2 clients dans le test, trop peu pour juger.

**Recommandation.** N'inviter sur le montant prédit que si l'erreur du profil reste sous 25 % de ce qu'il dépense. En pratique, cela revient à se fier au chiffre à partir de 1 550 € prédits : au-dessus, aucun profil ne dépasse 25 % d'erreur, et même les clients à un seul achat restent sous 20 %. Cette règle couvre 389 clients sur 700, qui pèsent 73 % du prochain achat prédit (994 000 € sur 1 369 000 €). En dessous de 1 550 €, le chiffre ne doit pas décider seul d'une invitation.

Pourquoi 25 % : dans le bas du fichier, on passe d'un quart de clients au suivant avec 350 à 470 € de plus, soit à peu près un quart du montant. Avec une erreur plus grande, on ne sait plus dans quel quart se trouve vraiment le client.

## Q5 : Repérer les départs

## Q6 : 40 appels par boutique et par mois

## Q7 : Combien de types de clients ?

## Q8 : Quel traitement pour chaque groupe ?

## Q9 : Achats atypiques

## Synthèse
