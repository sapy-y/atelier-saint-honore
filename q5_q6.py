# Q5 : repérer les clients qui risquent de partir
# Q6 : choisir qui appeler (40 appels par boutique et par mois)
# Lancer depuis le dossier du dépôt : python q5_q6.py

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

from preparation import initialisation

# Préparation commune du groupe (étape 0). depart = 1 si le client n'est pas revenu.
df = initialisation()

# ---------------- Q5 ----------------

# Découpage 70 % / 30 %. stratify garde la même part de départs des deux côtés.
# random_state fixe le tirage : on obtient le même découpage à chaque lancement.
train, test = train_test_split(df, test_size=0.3, stratify=df["depart"], random_state=42)

# Exploration, sur l'entraînement seulement pour ne pas regarder le test.
# On n'utilise ni est_revenu_6m ni depart pour prédire (c'est la réponse),
# ni montant_prochain_achat_eur, rapport_achats_pro, recule (information du futur).
candidates = ["anciennete_mois", "nb_achats_12m", "panier_moyen_eur",
              "montant_euro", "part_retours", "retours", "demandes_sav"]
print("Moyennes (0 = revenu, 1 = parti) :")
print(train.groupby("depart")[candidates].mean().T.round(2))
print("\nCorrélations entre les colonnes :")
print(train[candidates].corr().round(2).to_string())
for colonne in ["carte_fidelite", "canal_prefere"]:
    print("\nTaux de départ selon", colonne)
    print(train.groupby(colonne)["depart"].mean().round(2))

# Choix des colonnes :
# - les partis ont en moyenne moins d'ancienneté, moins d'achats, un panier plus
#   faible et une plus grande part de retours ;
# - lien avec Q2 : le montant cumulé y donne le plus grand écart de taux de retour
#   entre tranches haute et basse (29 points). Ici on l'écarte quand même, car
#   montant = achats x panier : on garde ces deux composantes. Il est très lié aux
#   achats (0,84) et au panier (0,85) et pèserait en double dans les distances ;
# - retours et demandes_sav : moyennes presque identiques dans les deux groupes ;
# - carte et canal : écarts de taux de départ limités (moins de 10 points entre les
#   grands groupes) ; on garde un modèle simple, avec des colonnes numériques.
colonnes = ["anciennete_mois", "nb_achats_12m", "panier_moyen_eur", "part_retours"]

X_train, y_train = train[colonnes], train["depart"]
X_test, y_test = test[colonnes], test["depart"]

# KNN : on classe un client d'après les k clients les plus proches (méthode vue en
# cours, adaptée à une réponse oui/non, contrairement à la régression linéaire qui
# prédit un nombre et à k-means qui n'utilise pas la réponse).
# StandardScaler met les colonnes à la même échelle, sinon le panier (en euros)
# dominerait les distances. Dans le pipeline, il est appris sur l'entraînement seul.
modele = make_pipeline(StandardScaler(), KNeighborsClassifier())

# Choix de k par validation croisée en 5 parties, sur l'entraînement seulement.
# k impair : pas d'égalité dans le vote. Critère : la précision, car la direction
# veut éviter d'appeler des clients qui seraient revenus.
recherche = GridSearchCV(modele, {"kneighborsclassifier__n_neighbors": list(range(3, 52, 2))},
                         cv=5, scoring="precision")
recherche.fit(X_train, y_train)
meilleur = recherche.best_estimator_
k = recherche.best_params_["kneighborsclassifier__n_neighbors"]
print(f"\nk retenu : {k} (précision en validation croisée : {recherche.best_score_:.1%})")

# Évaluation sur le test.
prediction = meilleur.predict(X_test)
vrais_revenus, fausses_alertes, departs_rates, vrais_departs = confusion_matrix(y_test, prediction).ravel()
precision = vrais_departs / (vrais_departs + fausses_alertes)
rappel = vrais_departs / (vrais_departs + departs_rates)

# L'exactitude seule ne suffit pas : répondre "parti" pour tout le monde donne déjà
# une exactitude égale à la part de départs, sans rien distinguer. Elle ne sépare pas
# non plus les départs ratés des fausses alertes.
print(f"\nTest : {len(test)} clients, dont {y_test.sum()} partis")
print(f"Vrais départs repérés : {vrais_departs}")
print(f"Départs ratés         : {departs_rates}")
print(f"Fausses alertes       : {fausses_alertes}")
print(f"Revenus bien reconnus : {vrais_revenus}")
print(f"Précision : {precision:.1%} | Rappel : {rappel:.1%}")
print(f"Exactitude : {accuracy_score(y_test, prediction):.1%} "
      f"(en disant 'parti' pour tous : {y_test.mean():.1%})")

# ---------------- Q6 ----------------

# Critère de la direction : mieux vaut rater des départs qu'appeler pour rien.
# On regarde donc la part de vrais départs parmi les appelés.
# On mesure sur le test : le modèle n'a pas appris sur ces clients.

# predict_proba : ici, la part des k voisins qui sont partis. C'est le score de risque.
test = test.copy()
test["score"] = meilleur.predict_proba(X_test)[:, 1]
# Classement du plus risqué au moins risqué (client_id départage les égalités,
# sans regarder la réponse).
classement = test.sort_values(["score", "client_id"], ascending=[False, True])

# 40 appels pour environ 6400 / 24 clients par boutique, soit 15 % des clients.
part_appelee = 40 / (6400 / 24)
nb_appels = round(len(test) * part_appelee)
appeles = classement.head(nb_appels)
hasard = y_test.mean()  # part de vrais départs attendue avec des appels au hasard
print(f"\n{nb_appels} appels sur le test ({part_appelee:.0%} des clients)")
print(f"Vrais départs parmi les appelés : {appeles['depart'].sum()} sur {nb_appels} "
      f"({appeles['depart'].mean():.1%})")
print(f"Au hasard : {hasard:.1%}, soit environ {hasard * nb_appels:.1f} vrais départs")

# Choix d'un seuil plus strict que 0,5. Il est choisi sur l'entraînement (scores de
# validation croisée), pour ne pas le régler sur le test.
scores_train = cross_val_predict(meilleur, X_train, y_train, cv=5, method="predict_proba")[:, 1]
essais = {}
for seuil in [0.5, 0.6, 0.7, 0.8]:
    choisis = scores_train >= seuil
    # il faut assez de clients pour remplir la capacité d'appels (15 %)
    if choisis.mean() >= part_appelee:
        essais[seuil] = y_train[choisis].mean()
seuil_retenu = max(essais, key=essais.get)

print("\nEssai de seuils sur le test :")
for seuil in [0.5, 0.6, 0.7, 0.8]:
    choisis = test[test["score"] >= seuil]
    part = f"{choisis['depart'].mean():.1%}" if len(choisis) else "-"
    print(f"seuil {seuil} : {len(choisis)} clients au-dessus, vrais départs : {part}")
print(f"Seuil retenu (d'après l'entraînement) : {seuil_retenu}")

# Qui appeler : dans chaque boutique, les clients au-dessus du seuil, les plus
# risqués d'abord, 40 au maximum par mois.
# Sur le test (petit échantillon), la capacité est ramenée à 15 % des clients : on
# part donc des appelés ci-dessus et on garde ceux qui dépassent le seuil.
liste = appeles[appeles["score"] >= seuil_retenu]
liste = liste.sort_values(["boutique_principale", "score"], ascending=[True, False])
print("\nListe d'appels par boutique :")
print(liste[["boutique_principale", "client_id", "score"]].round(2).to_string(index=False))

# Gain par rapport au hasard, à nombre d'appels égal.
n = len(liste)
partis = liste["depart"].sum()
print(f"\nRègle retenue : {n} appels, {partis} vrais départs ({partis / n:.1%}), "
      f"{n - partis} appels inutiles")
print(f"Gain sur le hasard : environ {partis - hasard * n:.1f} vrais départs de plus")

# Ce que ça rapporte : on ne sait pas si un appel fait revenir le client. On donne
# donc la valeur EN JEU (un panier moyen par vrai départ contacté), pas un gain assuré.
valeur = liste.loc[liste["depart"] == 1, "panier_moyen_eur"].sum()
valeur_hasard = n * (test["panier_moyen_eur"] * test["depart"]).mean()
print(f"Valeur en jeu : {valeur:,.0f} EUR avec notre liste, "
      f"contre environ {valeur_hasard:,.0f} EUR au hasard")
