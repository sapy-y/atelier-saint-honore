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

**H1 : Les directeurs de boutique pensent que la baisse est liée aux touristes.**
Selon les directeurs de boutique, la baisse du panier vient principalement des touristes, c'est-à-dire des clients qui habitent dans un autre pays que celui où se trouve la boutique.
Leur explication est assez simple : les touristes viennent souvent faire des achats ponctuels, par exemple pour acheter des cadeaux, et ne reviennent pas forcément pour effectuer d'autres achats.
Pour vérifier cette idée, nous allons comparer le rapport_prochain des touristes avec celui des clients locaux. Nous regarderons ensuite si les résultats changent selon le canal d'achat.

**H2 : L'équipe digitale pense que la baisse vient des achats en ligne.**
Pour l'équipe digitale, ce sont surtout les achats sur Internet qui expliquent la baisse du panier.
L'idée est que les clients qui achètent en ligne ont tendance à faire des achats plus rapides et parfois moins importants que ceux qui se rendent directement en boutique, où ils peuvent bénéficier des conseils des vendeurs.
Pour vérifier cette hypothèse, nous allons comparer le rapport_prochain des clients qui achètent en boutique, en ligne ou sur les deux canaux. Nous regarderons également si le fait d'être touriste ou local peut avoir une influence sur les résultats.
**Méthode.** 
Nous avons comparé la médiane du rapport_prochain (prochain achat divisé par le panier habituel) entre les groupes, car 77 % des clients sont sous 1 et le simple « recule oui/non » les distingue peu. Nous avons vérifié la taille des groupes : 151 locaux et 549 touristes, 404 clients en boutique, 157 en ligne et 139 en mixte.

**Qui a raison ?**
 Aucun des deux. Les touristes (médiane 0,767) et les locaux (0,776) se comportent presque pareil, et les canaux aussi : boutique 0,771, en ligne 0,762, mixte 0,767.

**Où le panier recule-t-il vraiment ?** 
Chez 538 clients sur 700 (77 %). Le seul groupe qui ne recule pas est celui de la carte or : 38 clients sur 101 reculent (37,6 %), contre 500 sur 599 (83,5 %) sans carte or.

**Où agir en priorité ?** 
Pas sur les touristes ni sur le web. Nous pensons qu'il faudrait se tourner vers ce que fait le programme de la carte or pour les 599 autres clients. C'est une piste à tester : on voit un lien avec la carte, pas une cause.

## Q2 : Le montant cumulé est-il un bon indicateur ?

**Méthode.** 
Le sujet ne dit pas ce qu'est un bon client. Pour nous, c'est un client qui revient dans les 6 mois. Nous avons comparé le montant des clients revenus et non revenus, puis nous avons coupé les clients en 4 groupes de 175 selon leur montant, pour voir si le taux de retour monte avec le montant. Nous avons refait la même chose avec le nombre d'achats, le panier moyen et l'ancienneté.

**Ce que mesure le montant.**
 Le montant, c'est le nombre d'achats multiplié par le panier moyen : il mélange donc deux informations. Les clients qui reviennent ont un montant plus élevé (médiane de 6 297 € contre 4 601 €). Le taux de retour passe de 26 % dans le groupe au montant le plus bas à 55 % dans le groupe au montant le plus haut.

**Combien de clients sont mal classés.** 
Dans les deux groupes extrêmes (350 clients), 124 sont mal classés, soit 35 % : 78 clients à gros montant ne sont pas revenus, et 46 clients à petit montant sont revenus. Au hasard, il y en aurait 175. Le montant fait donc mieux que le hasard, mais il se trompe encore une fois sur trois.

**Que recommander ?** 
Aucune autre colonne ne fait mieux : l'écart de taux de retour entre le groupe le plus haut et le plus bas est de 0,29 pour le montant, contre 0,23 pour le nombre d'achats, 0,21 pour le panier et 0,17 pour l'ancienneté. Nous recommandons de garder le montant comme repère, mais de ne pas décider avec lui seul, et d'utiliser plusieurs colonnes ensemble pour repérer les départs (Q5).
## Q3 : Montant du prochain achat

Code : `q3_q4.py`, qui demande aussi scikit-learn et matplotlib (`pip install scikit-learn matplotlib`).

Pour préparer les invitations à la collection, on veut estimer ce que chaque client dépensera à son prochain achat. On prédit un montant : c'est une régression.

Une régression linéaire à plusieurs variables, comparée à un kNN, sur le même découpage : 490 clients pour apprendre, 210 mis de côté pour juger. Les deux modèles partent de ce qu'on sait d'un client avant de l'inviter : panier moyen, nombre d'achats, ancienneté, retours, demandes SAV, carte, canal et touriste. Le montant cumulé est laissé de côté, car il répète achats et panier (Q2). Pour le kNN, le nombre de voisins est choisi par validation croisée sur les clients d'apprentissage (k = 7).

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

Savoir sur quels clients le montant prédit est fiable et sur lesquels il se trompe, pour ne pas inviter quelqu'un sur un chiffre fantaisiste.

On regarde les erreurs de la régression (montant réel moins montant prédit) sur les 210 clients du test, d'abord sur un graphique, puis profil par profil : canal, touriste, carte, ancienneté, nombre d'achats, niveau du montant prédit et clients atypiques. Pour chaque profil, on compare l'erreur à celle du modèle "moyenne" sur les mêmes clients, et on la rapporte à ce qu'ils dépensent vraiment.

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
**Ce que nous avons compris :** repérer avant six mois les clients qui risquent de ne pas revenir, pour qu'un vendeur puisse les appeler.

**Méthode :** KNN, car la réponse est oui/non et connue sur le passé. La régression linéaire prédit un nombre ; k-means forme des groupes sans utiliser la réponse. Colonnes choisies par exploration : ancienneté, nombre d'achats, panier moyen, part de retours. Le futur achat et les colonnes qui en dépendent sont exclus. En Q2, le montant cumulé donne le plus grand écart de taux de retour entre tranches (29 points) ; nous gardons à sa place ses deux composantes, achats et panier, pour éviter de répéter l'information.

**Vérifications :** découpage 70/30 avec la même part de départs, mise à l'échelle apprise sur l'entraînement, k = 39 choisi par validation croisée.

**Résultats (test, 210 clients, 124 partis) :** 106 départs repérés, 18 ratés, 71 fausses alertes (précision 59,9 %, rappel 85,5 %). L'exactitude est de 57,6 %, contre 59,0 % en disant « parti » pour tous.

**Conclusion :** au seuil 0,5, on ne peut pas se fier au oui/non du modèle. Le score sert seulement à classer les clients par priorité.


## Q6 : 40 appels par boutique et par mois
**Critère :** préférer la précision, quitte à rater des départs.

**Résultats (test) :** avec 15 % des clients appelés (40 sur environ 267 par boutique), 26 des 32 appelés sont partis (81,2 %), contre 59,0 % attendus au hasard, soit environ 7 vrais départs de plus. Le seuil 0,6 a été retenu d'après l'entraînement.

**Recommandation :** dans chaque boutique, appeler les clients dont le score est d'au moins 0,6, du plus risqué au moins risqué, 40 au maximum. Tester cette règle sur une période, avec un groupe non appelé, pour mesurer l'effet réel des appels.

**Ce que ça rapporte :** plus d'appels dirigés vers des clients qui partent. La valeur en euros affichée par le script est une valeur en jeu (un panier moyen par départ contacté), pas un gain assuré.

**Limites :** seulement 32 appels sur le test, donc le chiffre de 81,2 % est incertain. La liste du script porte sur les clients du test. On ne sait pas si un appel fait revenir un client.


## Q7 : Combien de types de clients ?

La question revient à se demander si les 3 niveaux de carte (aucune, argent, or) correspondent à de vrais types de clients. Il n'y a rien à prédire ici, donc nous avons utilisé le k-means pour regrouper les clients qui se ressemblent.

Pour former les groupes, nous avons pris le panier moyen, le nombre d'achats sur 12 mois, l'ancienneté, les retours et les demandes SAV. Nous avons laissé de côté la carte, puisque c'est elle que nous voulons juger, le montant cumulé, qui répète achats × panier (voir Q2), et les deux cibles, qui servent seulement à décrire les groupes après coup. Les colonnes sont standardisées avant le k-means, sinon le panier, qui se compte en milliers d'euros, aurait pesé beaucoup plus que les retours.

Pour choisir le nombre de groupes, nous avons regardé la méthode du coude (k de 1 à 7) et la silhouette (k de 2 à 6) : voir `q7_choix_k.png`. La silhouette est la meilleure pour k = 2 (0,46), mais ces deux groupes séparent seulement 99 gros clients du reste, ce qui ne suffit pas pour décider de plusieurs traitements. De k = 3 à k = 6, la silhouette reste autour de 0,30 et le coude se plie vers 3-4, donc les deux méthodes ne tranchent pas. Nous avons choisi k = 5 parce que c'est à partir de là que les gros clients se séparent en deux profils qui ne se traitent pas de la même façon. Nous n'avons pas pris 3 juste parce qu'il y a 3 cartes.

Nous avons aussi refait les groupes sans les 152 clients atypiques repérés avec un filtre large pour tester l'effet de leur présence sur la segmentation. Les deux groupes de gros clients disparaissent presque entièrement (91 de leurs 97 clients sont concernés) et la silhouette baisse à 0,20. Nous gardons donc tous les clients pour la segmentation : les retirer reviendrait à exclure une part importante du chiffre d'affaires. Ce filtre large est différent des règles plus ciblées utilisées en Q9, qui identifient 56 clients à vérifier commercialement.

Les 5 groupes (sur 700 clients) :

| Groupe | Clients | Portrait | Ne reviennent pas |
|---|---|---|---|
| Gros clients fidèles | 57 | panier d'environ 6 700 €, une dizaine d'achats par an, peu de retours | 35 % |
| Gros acheteurs à retours | 40 | panier d'environ 5 900 €, 8 à 9 achats, mais 2,6 retours en moyenne | 47 % |
| Anciens réguliers | 179 | clients depuis 5 ans en moyenne, 3 à 4 achats par an, panier plus petit (1 700 €) | 52 % |
| Récents occasionnels | 251 | un an et demi d'ancienneté, 2 achats, panier d'environ 2 200 €, aucun SAV | 66 % |
| Récents avec SAV | 173 | même profil que les précédents, mais avec 1,3 demande SAV en moyenne | 66 % |

Conclusion : on a 5 types de clients, et les cartes n'y correspondent pas. Dans chaque groupe, on retrouve à peu près la même répartition que dans tout le fichier (environ 48 % sans carte, 35 % argent, 14 % or). Les gros clients fidèles n'ont pas plus souvent la carte or que les clients récents. C'est vrai aussi quand on enlève les atypiques.

Recommandation : refaire les niveaux du programme de fidélité à partir de ces groupes plutôt que de garder ceux de 2015. Aujourd'hui, la carte or ne permet pas de reconnaître les clients qui rapportent le plus.

## Q8 : Quel traitement pour chaque groupe ?

Pour chaque groupe, nous avons calculé le chiffre d'affaires des 12 derniers mois (somme du montant de chaque client), sa part du total et le taux de clients qui ne reviennent pas. Nous avons ensuite extrapolé à toute la clientèle en multipliant par 6 400 / 700. Ça suppose que les 700 clients du fichier sont représentatifs des 6 400, ce qu'on ne peut pas vérifier : les montants extrapolés sont des ordres de grandeur.

Nous avons jugé la valeur d'un groupe sur le chiffre d'affaires médian de ses clients, et pas sur le montant cumulé client par client, puisque Q2 montre qu'il classe mal les clients pris un par un. Un groupe est de forte valeur si sa médiane dépasse le quart supérieur du fichier (9 277 €), de valeur moyenne si elle dépasse la médiane du fichier (5 309 €), et de faible valeur sinon. Pour les départs, nous avons mis la limite à 40 % : chez des clients qui rapportent autour de 50 000 € par an, en perdre presque un sur deux coûte trop cher pour ne rien faire.

| Groupe | CA sur 12 mois | Part du CA | CA extrapolé (6 400 clients) | Traitement |
|---|---|---|---|---|
| Gros clients fidèles | 3,63 M€ | 41 % | environ 33 M€ | avant-première |
| Gros acheteurs à retours | 1,96 M€ | 22 % | environ 18 M€ | relance, après vérification |
| Récents occasionnels | 1,21 M€ | 14 % | environ 11 M€ | rien |
| Anciens réguliers | 1,10 M€ | 12 % | environ 10 M€ | invitation |
| Récents avec SAV | 0,96 M€ | 11 % | environ 9 M€ | rien |

Le groupe qui pèse le plus est celui des gros clients fidèles : 8 % des clients, mais 41 % du chiffre d'affaires, soit environ 33 M€ par an sur toute la clientèle si le fichier est représentatif. Ce sont eux qu'il faut soigner en priorité, avec l'avant-première de la collection.

Les gros acheteurs à retours rapportent beaucoup et presque la moitié ne revient pas, ce qui justifierait une relance. Mais leurs retours en série peuvent cacher de la revente parallèle : il faut d'abord vérifier leurs dossiers (Q9) et ne relancer que ceux qui sont de vrais clients.

Les anciens réguliers ont une valeur moyenne : une invitation à la collection suffit. Pour les deux groupes de clients récents, même s'ils partent souvent, leur valeur reste faible et on ne leur envoie rien de particulier. Au total, l'avant-première et la relance concernent moins de 100 clients sur 700, mais 63 % du chiffre d'affaires.

## Q9 : Achats atypiques

L'objectif est de repérer les clients dont le comportement d'achat mérite une vérification, sans considérer automatiquement qu'ils ont commis une fraude.

Nous avons retenu deux types de situations :
- Retours inhabituels : au moins 3 retours, ou plus de retours que d'achats sur les 12 derniers mois.
- Volumes d'achat très élevés : montant cumulé supérieur ou égal au 95e percentile (63 505,75 €), associé à un panier moyen ou à un nombre d'achats également très élevé. Les seuils du 95e percentile sont de 7 414,05 € pour le panier moyen et de 10 achats.
Ces règles permettent d'identifier :
- 25 clients présentant des retours inhabituels ;
- 34 clients présentant des volumes d'achat très élevés ;
- 3 clients présents dans les deux catégories.
Au total, 56 clients différents sont à vérifier. Ils représentent 8 % de la clientèle étudiée, mais environ 3,31 millions d'euros de chiffre d'affaires historique, soit 37,33 % du total.

Conclusion et recommandation : ces clients ne doivent pas être considérés comme suspects automatiquement. Il faut vérifier leurs dossiers, notamment la cohérence des achats et des retours, avant de décider d'une relance commerciale. Cette vérification est prioritaire car les montants concernés sont importants.

## Synthèse : feuille de route commerciale

Les analyses permettent de répartir les 700 clients en six actions commerciales. Les clients dont le dossier est à vérifier sont traités en priorité, puis viennent ceux qu'un vendeur doit rappeler avant qu'ils ne partent. Les autres reçoivent le traitement choisi pour leur groupe.

| Action commerciale | Pour qui | Clients | CA sur 12 mois | Part du CA | CA extrapolé (6 400 clients) |
|---|---|---:|---:|---:|---:|
| Vérification du dossier | les clients aux volumes ou retours inhabituels | 56 | 3 312 048 € | 37,33 % | 30,3 M€ |
| Rappel par un vendeur | les clients les plus à risque de chaque boutique | 104 | 381 791 € | 4,30 % | 3,5 M€ |
| Avant-première | les gros clients fidèles | 32 | 1 544 024 € | 17,40 % | 14,1 M€ |
| Invitation | les anciens réguliers | 173 | 1 094 588 € | 12,34 % | 10,0 M€ |
| Relance | les gros acheteurs à retours sans dossier à vérifier | 16 | 744 955 € | 8,40 % | 6,8 M€ |
| Rien | les clients récents qui ne sont pas appelés | 319 | 1 794 888 € | 20,23 % | 16,4 M€ |
| **Total** | | **700** | **8 872 294 €** | **100 %** | **81,1 M€** |

**Les priorités commerciales sont les suivantes :**

- **Vérifier les 56 clients aux achats atypiques** avant toute relance, car ils représentent 37,33 % du chiffre d'affaires historique. On y trouve surtout de gros clients : 25 gros clients fidèles et 24 gros acheteurs à retours. Ceux dont le dossier est en règle rejoignent ensuite l'action de leur groupe, l'avant-première pour les premiers et la relance pour les seconds.
- **Rappeler 104 clients qui risquent de partir** : dans chaque boutique, les plus menacés d'abord, dans la limite des 40 appels par mois (cela fait 3 à 6 clients par boutique dans le fichier). Ce sont presque tous des clients récents (102 sur 104). Dans le fichier, 72 % d'entre eux ne sont effectivement pas revenus, contre 59 % pour l'ensemble des clients : la liste vise nettement mieux que le hasard. La règle d'appel avait d'abord été évaluée sur 210 clients mis de côté (32 appels) ; ici, elle est appliquée aux 700 clients.
- **Inviter à l'avant-première les 32 gros clients fidèles**, qui représentent 17,40 % du chiffre d'affaires. Leur prochain achat est estimé à 116 000 € au total, et cette estimation est fiable pour chacun d'eux.
- **Inviter à la collection les 173 anciens réguliers** (12,34 % du chiffre d'affaires). Leur prochain achat est estimé à 259 000 € au total, mais le chiffre n'est fiable que pour 74 d'entre eux : sous 1 550 € de montant prédit, l'estimation se trompe trop pour décider sur ce seul chiffre. C'est donc leur groupe qui justifie l'invitation, et on peut commencer par ces 74.
- **Relancer les 16 gros acheteurs à retours qui n'ont pas de dossier à vérifier** (8,40 % du chiffre d'affaires). Les 24 autres attendent la fin de la vérification.
- **Laisser tranquilles les 319 autres clients récents.** Ensemble, ils pèsent 20,23 % du chiffre d'affaires et ils partent souvent (64 %), mais chacun rapporte moins que le client médian du fichier (4 893 € contre 5 309 €), d'où le choix de ne rien leur proposer de particulier. Les plus menacés d'entre eux sont déjà dans la liste d'appels.

**Ce qui est en jeu.** Les invitations, avant-première comprise, concernent 205 clients dont le prochain achat est estimé à environ 376 000 € dans le fichier, soit de l'ordre de 3,4 M€ sur les 6 400 clients. Les appels portent sur 382 000 € de chiffre d'affaires annuel, mais personne ne sait encore combien de clients un appel fait revenir : c'est pourquoi nous proposons de tester la règle avec un groupe de clients non appelés. Quant à la vérification, elle porte sur plus d'un tiers du chiffre d'affaires : c'est l'action où une erreur coûterait le plus cher.

**Conclusion générale :** la segmentation permet de ne pas appliquer la même stratégie à tous les clients. La marque doit protéger ses clients les plus rentables, vérifier les comportements atypiques avant de relancer, et adapter ses actions aux besoins de chaque groupe.

Deux décisions de fond vont avec cette feuille de route. D'abord, ne plus juger un client sur son seul montant cumulé. Ensuite, refaire les niveaux de la carte de fidélité à partir des cinq types de clients que nous avons identifiés : la carte or est le seul groupe où le panier ne recule pas, mais elle est aujourd'hui distribuée sans lien avec la valeur réelle des clients.

Les chiffres d'affaires présentés sont des montants historiques observés sur la période étudiée : ils ne représentent ni des pertes certaines ni des revenus futurs garantis. Les montants extrapolés supposent que les 700 clients du fichier ressemblent aux 6 400 : ce sont des ordres de grandeur.
