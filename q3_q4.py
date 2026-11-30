import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score

from preparation import initialisation
from atypiques import atypiques

pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 10)


def rmse(y_vrai, y_predit):
    return mean_squared_error(y_vrai, y_predit) ** 0.5


def afficher_erreur(nom, y_vrai, y_predit):
    print(f"{nom} : RMSE = {rmse(y_vrai, y_predit):.0f} euros, R2 = {r2_score(y_vrai, y_predit):.3f}")


def choisir_k(X, y):
    # KFold et pas StratifiedKFold : nous prédisons un montant, il n'y a pas de classes à répartir
    # de la même façon dans les cinq paquets. cross_val_score note chaque tour avec le R2.
    cv = KFold(5, shuffle=True, random_state=42)
    scores = {}

    for k in [1, 3, 5, 7, 11, 15, 21, 31, 51]:
        modele = make_pipeline(StandardScaler(), KNeighborsRegressor(k))
        score = cross_val_score(modele, X, y, cv=cv)
        scores[k] = score.mean()
        print(f"  k = {k:2d} : R2 moyen = {score.mean():.3f}, écart-type = {score.std():.3f}")

    return max(scores, key=scores.get)


def erreur_par_profil(res, colonne):
    groupes = res.groupby(colonne, observed=True)

    tableau = pd.DataFrame({
        "effectif": groupes["reel"].count(),
        "montant_reel": groupes["reel"].mean(),
        "rmse_modele": groupes["carre_modele"].mean() ** 0.5,
        "rmse_moyenne": groupes["carre_moyenne"].mean() ** 0.5,
        "residu_moyen": groupes["residu"].mean(),
    })
    tableau["erreur_pct"] = 100 * tableau["rmse_modele"] / tableau["montant_reel"]

    return tableau.round().astype(int)


df = initialisation()


# 
# Q3 : combien chaque client va-t-il dépenser à son prochain achat ?
# 

# Le canal et la carte sont du texte : passons-les en colonnes 0/1.
# "boutique" et "aucune" servent de référence : leurs colonnes restent toutes à 0.
# Les 21 cartes vides gardent leur propre colonne, pour ne pas les compter comme "aucune".
df["en_ligne"] = (df["canal_prefere"] == "en ligne").astype(int)
df["mixte"] = (df["canal_prefere"] == "mixte").astype(int)
df["carte_or"] = (df["carte_fidelite"] == "or").astype(int)
df["carte_argent"] = (df["carte_fidelite"] == "argent").astype(int)
df["carte_inconnue"] = (df["carte_fidelite"] == "Inconnue").astype(int)

df["atypique"] = 0
df.loc[atypiques(df).index, "atypique"] = 1

# Gardons ce que nous savons d'un client au moment d'envoyer les invitations : combien il dépense (panier),
# à quel rythme (achats), depuis quand (ancienneté), ses retours et ses demandes SAV, sa carte,
# et les deux pistes de Q1 (touriste et canal).
# Le montant cumulé n'y est pas : il vaut exactement achats x panier (Q2), il répéterait deux colonnes.
# Pas de est_revenu_6m, rapport_achats_pro, recule ni depart non plus : ils sortent de la cible
# ou de ce qui se passe après l'invitation, le modèle tricherait.
# Les colonnes de la boutique décrivent le magasin, et le panier du client dit déjà ce qu'il y dépense.
colonnes = ["panier_moyen_eur", "nb_achats_12m", "anciennete_mois", "retours", "demandes_sav",
            "touriste", "en_ligne", "mixte", "carte_or", "carte_argent", "carte_inconnue"]
X = df[colonnes]
y = df["montant_prochain_achat_eur"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)


print("RÉFÉRENCES À BATTRE (SUR LE TEST)")
moyenne_tr = y_tr.mean()
afficher_erreur("Modèle moyenne", y_te, [moyenne_tr] * len(y_te))
afficher_erreur("Règle prochain achat = panier moyen", y_te, X_te["panier_moyen_eur"])


print("\nRÉGRESSION LINÉAIRE")
# Pas de standardisation : chaque coefficient garde son unité et se lit directement en euros.
regression = LinearRegression()
regression.fit(X_tr, y_tr)
afficher_erreur("Régression linéaire", y_te, regression.predict(X_te))
print(pd.Series(regression.coef_, index=colonnes).round(2))
print("constante :", round(regression.intercept_, 2))

# Lecture des coefficients, chacun à profil égal par ailleurs :
# - 1 euro de panier moyen en plus, c'est 0,52 euro de plus au prochain achat ;
# - un achat de plus sur l'année, c'est 34 euros de plus ;
# - un mois d'ancienneté en plus ne change presque rien (+0,35 euro) ;
# - chaque retour fait perdre 89 euros au prochain achat, chaque demande SAV 67 euros ;
# - la carte or ajoute 835 euros par rapport à un client sans carte, alors que la carte argent (-30)
#   et la carte inconnue (-2) ne changent presque rien ;
# - être touriste (-5), acheter en ligne (+41) ou sur les deux canaux (+22) pèse très peu à côté
#   d'une erreur typique de 390 euros.
# La constante (390 euros) serait le prochain achat d'un client avec un panier nul, qui n'existe pas
# dans le fichier : elle ne se lit pas toute seule.


print("\nKNN")
# kNN mesure des distances, donc il faut standardiser, sinon le panier (des milliers d'euros)
# écraserait les retours ou les colonnes 0/1. La standardisation est dans le pipeline pour être
# refaite à chaque tour de la validation croisée, sur les seules lignes d'apprentissage.
# k est choisi sur l'apprentissage, le test ne sert qu'à la note finale.
print("Choix de k :")
k = choisir_k(X_tr, y_tr)
knn = make_pipeline(StandardScaler(), KNeighborsRegressor(k))
knn.fit(X_tr, y_tr)
afficher_erreur(f"kNN avec k = {k}", y_te, knn.predict(X_te))

# k = 7 a le meilleur R2 moyen (0,680). k = 11 est un peu plus stable (écart-type 0,019 contre 0,033)
# pour presque le même score, les deux se valent. Dans tous les cas kNN reste loin derrière la régression
# (572 euros d'erreur contre 390) : dans sa distance, le canal, la carte ou le fait d'être touriste
# comptent autant que le panier, alors que c'est surtout le panier qui fait le montant.


print("\nAVEC ET SANS LES CLIENTS ATYPIQUES")
# Retirons les atypiques de l'apprentissage seulement. Le test reste le même pour tout le monde,
# sinon la comparaison ne voudrait rien dire.
normal_tr = df.loc[X_tr.index, "atypique"] == 0

regression_sans = LinearRegression()
regression_sans.fit(X_tr[normal_tr], y_tr[normal_tr])

print("Choix de k sans les atypiques :")
k_sans = choisir_k(X_tr[normal_tr], y_tr[normal_tr])
knn_sans = make_pipeline(StandardScaler(), KNeighborsRegressor(k_sans))
knn_sans.fit(X_tr[normal_tr], y_tr[normal_tr])

normal_te = df.loc[X_te.index, "atypique"] == 0
atypique_te = df.loc[X_te.index, "atypique"] == 1
modeles = {
    "Régression avec atypiques": regression,
    "Régression sans atypiques": regression_sans,
    f"kNN avec atypiques (k = {k})": knn,
    f"kNN sans atypiques (k = {k_sans})": knn_sans,
}

print("RMSE sur le test (euros) :")
for nom, modele in modeles.items():
    prediction = pd.Series(modele.predict(X_te), index=X_te.index)
    print(f"  {nom} : tout le test {rmse(y_te, prediction):.0f}, "
          f"clients normaux {rmse(y_te[normal_te], prediction[normal_te]):.0f}, "
          f"atypiques {rmse(y_te[atypique_te], prediction[atypique_te]):.0f}")

# Sans les atypiques, la régression fait un peu moins bien partout, même sur les clients normaux
# (397 euros contre 391), et nettement moins bien sur les atypiques (433 contre 385).
# kNN gagne un peu sur les clients normaux mais s'effondre sur les atypiques (1586 euros) :
# il n'a plus de voisins qui leur ressemblent. Les atypiques sont surtout de gros paniers,
# justement ceux que nous voudrons inviter : gardons-les.


# ============================================================
# Q4 : sur quels profils l'estimation est-elle fiable ?
# ============================================================

res = pd.DataFrame({"reel": y_te, "predit": regression.predict(X_te)})
res["residu"] = res["reel"] - res["predit"]

plt.scatter(res["predit"], res["residu"], alpha=0.6)
plt.plot([res["predit"].min(), res["predit"].max()], [0, 0], color="red")
plt.xlabel("montant prédit (euros)")
plt.ylabel("résidu = réel - prédit (euros)")
plt.title("Résidus de la régression sur les 210 clients du test")
plt.savefig("q4_residus.png", dpi=120)
plt.close()

# Le nuage n'a pas de forme particulière : pas d'entonnoir, pas de U. La droite convient, et l'erreur
# ne grandit pas avec le montant prédit, elle reste entre -500 et +500 euros à peu près partout.
# Une même erreur pèse donc beaucoup plus lourd sur un petit montant que sur un gros.

test = df.loc[X_te.index]
res["canal"] = test["canal_prefere"]
res["touriste"] = test["touriste"].map({0: "local", 1: "touriste"})
res["carte"] = test["carte_fidelite"]
res["anciennete"] = pd.cut(test["anciennete_mois"], [0, 6, 12, 24, 48, 120],
                           labels=["0-6 mois", "6-12 mois", "12-24 mois", "24-48 mois", "48 mois et plus"])
res["achats"] = pd.cut(test["nb_achats_12m"], [0, 1, 3, 6, 20],
                       labels=["1 achat", "2-3 achats", "4-6 achats", "7 achats et plus"])
res["montant_predit"] = pd.qcut(res["predit"], 4, labels=["bas", "moyen-bas", "moyen-haut", "haut"])
res["atypique"] = test["atypique"].map({0: "normal", 1: "atypique"})

res["carre_modele"] = res["residu"] ** 2
res["carre_moyenne"] = (res["reel"] - moyenne_tr) ** 2

# Pour chaque profil : rmse_moyenne est l'erreur que nous ferions en donnant la moyenne à ces mêmes clients,
# residu_moyen positif veut dire que le modèle les sous-estime, et erreur_pct rapporte l'erreur
# au montant qu'ils dépensent vraiment.
profils = ["canal", "touriste", "carte", "anciennete", "achats", "montant_predit", "atypique"]

print("\nERREUR DE LA RÉGRESSION PAR PROFIL (SUR LE TEST)")
for colonne in profils:
    print(erreur_par_profil(res, colonne))
    print()

# Domaine de validité : la droite donne un chiffre pour n'importe quel client, même très différent
# de ceux qu'elle a vus. Ici les atypiques faisaient partie de l'apprentissage, et elle les prédit
# aussi bien que les autres (385 euros d'erreur, 13 % de leur montant). Sans eux, l'erreur sur ces
# clients monte (voir Q3). Pour un client au-delà des valeurs du fichier, par exemple un panier
# au-dessus de 12 685 euros, la droite continuerait sans prévenir.


print("RÈGLE D'INVITATION")
# Servons-nous du montant prédit seulement quand l'erreur du profil reste sous 25 % de ce qu'il dépense.
# Pourquoi 25 % : dans le bas du fichier, un quart de clients dépense 350 à 470 euros de plus que le
# précédent, soit à peu près un quart du montant. Une erreur plus grande mélangerait deux quarts voisins.
# Les deux quarts du bas des montants prédits dépassent ce seuil (29 et 31 %), la frontière est donc
# la médiane des montants prédits. Vérifions qu'au-dessus, aucun profil ne dépasse 25 %.
seuil = res["predit"].median()
au_dessus = res[res["predit"] >= seuil]

print("Erreur la plus forte d'un profil au-dessus du seuil :")
for colonne in profils:
    print(f"  {colonne} : {erreur_par_profil(au_dessus, colonne)['erreur_pct'].max()} %")

df["montant_predit"] = regression.predict(X)
fiables = df[df["montant_predit"] >= seuil]
part = 100 * fiables["montant_predit"].sum() / df["montant_predit"].sum()

print(f"\nSeuil : montant prédit d'au moins {seuil:.0f} euros")
print(f"Clients au-dessus du seuil : {len(fiables)} sur {len(df)}")
print(f"Leur prochain achat prédit : {fiables['montant_predit'].sum():.0f} euros, "
      f"soit {part:.0f} % du total prédit ({df['montant_predit'].sum():.0f} euros)")
