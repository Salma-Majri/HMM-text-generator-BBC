"""HMM BBC News : générateur de texte et étiqueteur de thèmes. Supervisé vs Baum-Welch.
Lancer :   streamlit run app.py
Les modèles pré-entraînés sont produits par :   python -m src.evaluate
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.pipeline import HMM, Vocab, load_data, mapping_etats_categories, nettoyer, split

st.set_page_config(page_title="HMM BBC News", page_icon="📰", layout="wide")
COULEURS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860", "#DA8BC3", "#8C8C8C"]
EXEMPLE = ("The prime minister told the election campaign that the government will cut taxes. "
           "Meanwhile England won the match against Wales with a late goal from the captain.")


# =====================================================================  chargement (mis en cache)
@st.cache_resource
def charger():
    info = json.load(open("models/vocab.json"))
    vocab = Vocab([], size=0)                                  # vocabulaire vide puis rempli depuis le fichier
    vocab.itos = info["itos"]; vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
    sup = HMM.load("models/hmm_sup.npz")
    uns = HMM.load("models/hmm_unsup.npz")
    mp = {int(k): info["categories"][v] for k, v in info["mapping"].items()}   # état -> nom de catégorie
    metrics = json.load(open("results/metrics.json", encoding="utf-8")) if os.path.exists("results/metrics.json") else {}
    return vocab, info["categories"], sup, uns, mp, metrics


@st.cache_data
def donnees(_vocab, max_len=200):
    df = load_data()
    train, test = split(df)
    cats = sorted(df["category"].unique())
    Xtr = [_vocab.encode(t, max_len) for t in train["tokens"]]
    Xte = [_vocab.encode(t, max_len) for t in test["tokens"]]
    return Xtr, train["category"].map(cats.index).values, Xte, test["category"].map(cats.index).values


vocab, CATS, SUP, UNS_PRE, MAP_PRE, METRICS = charger()
C = len(CATS)


# =====================================================================  composants réutilisés par les deux onglets
def heatmap(M, lignes, colonnes, titre, fmt="{:.3f}", log=False):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.imshow(np.log10(M) if log else M, cmap="viridis" if log else "Blues")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8,
                    color="black" if (log and i == j) or (not log and M[i, j] < M.max() / 2) else "white")
    ax.set_xticks(range(len(colonnes))); ax.set_xticklabels(colonnes, rotation=30, fontsize=8)
    ax.set_yticks(range(len(lignes))); ax.set_yticklabels(lignes, fontsize=8)
    ax.set_title(titre, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return fig


def mots_colores(mots, etats, noms):
    """HTML : chaque mot surligné avec la couleur de son état."""
    html = " ".join(f"<span style='background:{COULEURS[s % len(COULEURS)]}33;border-bottom:3px solid "
                    f"{COULEURS[s % len(COULEURS)]};padding:1px 3px;margin:1px;border-radius:3px' "
                    f"title='{noms[s]}'>{m}</span>" for m, s in zip(mots, etats))
    legende = " ".join(f"<span style='color:{COULEURS[k % len(COULEURS)]};font-weight:bold'>■ {n}</span>"
                       for k, n in enumerate(noms))
    return f"<div style='line-height:2.1'>{html}</div><div style='font-size:0.85em'>{legende}</div>"


def bloc_parametres(model, noms):
    c1, c2 = st.columns([1, 1])
    c1.pyplot(heatmap(model.A, noms, noms, "Matrice de transition A (couleur = log10)", log=True))
    with c2:
        st.markdown("**Probabilités initiales π**")
        st.bar_chart(pd.DataFrame({"π": model.pi}, index=noms))
        st.caption("La diagonale de A est proche de 1 : un article reste dans le même thème mot après mot.")
    st.markdown("**Mots les plus probables de chaque état (lignes de B)**")
    st.dataframe(pd.DataFrame({n: m for n, m in zip(noms, model.top_words(vocab, 12))}), use_container_width=True)


def bloc_generation(model, noms, cle):
    st.markdown("#### Générer du texte")
    c = st.columns(5)
    depart = c[0].selectbox("État de départ", ["aléatoire (π)"] + noms, key=f"dep{cle}")
    T = c[1].slider("Température (chaos)", 0.2, 3.0, 1.0, 0.1, key=f"T{cle}")
    graine = c[2].number_input("Graine", 0, 100_000, 42, key=f"s{cle}")
    n_txt = c[3].slider("Nombre de textes", 1, 10, 3, key=f"n{cle}")
    longueur = c[4].slider("Mots par texte", 5, 40, 15, key=f"L{cle}")
    if st.button("Générer", type="primary", key=f"g{cle}"):
        rng = np.random.default_rng(int(graine))
        s0 = None if depart.startswith("aléatoire") else noms.index(depart)
        lignes = []
        for i in range(n_txt):
            w, s = model.sample(longueur, rng, T, start_state=s0)
            mots = vocab.decode(w)
            st.markdown(mots_colores(mots, s, noms), unsafe_allow_html=True)
            pred = CATS[SUP.classify(np.array(w))]
            st.caption(f"texte {i + 1} — états : {' → '.join(dict.fromkeys(noms[k] for k in s))}  |  "
                       f"catégorie prédite par le classifieur supervisé : **{pred}**")
            lignes.append({"texte": " ".join(mots), "etats": " ".join(noms[k] for k in s),
                           "categorie_predite": pred, "temperature": T, "graine": int(graine)})
        tab = pd.DataFrame(lignes)
        st.dataframe(tab, use_container_width=True)
        st.download_button("Télécharger CSV", tab.to_csv(index=False).encode("utf-8"),
                           f"generation_{cle}.csv", "text/csv", key=f"dl{cle}")
    st.caption("T < 1 : mots fréquents, texte très « thématique ». T > 1 : distribution aplatie, mots rares, "
               "changements de thème plus fréquents. Un HMM ne connaît ni la grammaire ni le sens : "
               "le texte est une suite de mots du bon thème, pas une phrase correcte.")


def bloc_viterbi(model, noms, cle, vers_categorie=None):
    st.markdown("#### Étiqueter un texte (Viterbi)")
    texte = st.text_area("Texte en anglais (collez un ou plusieurs articles)", EXEMPLE, height=110, key=f"t{cle}")
    toks = nettoyer(texte)
    inconnus = vocab.inconnus(toks)
    if not toks:
        st.warning("Aucun mot utilisable après nettoyage (mots vides et mots de moins de 3 lettres retirés).")
        return
    if inconnus:
        st.warning(f"{len(inconnus)} mot(s) hors vocabulaire remplacés par <unk> : {', '.join(sorted(set(inconnus))[:20])}")
    x = vocab.encode(toks)
    chemin = model.viterbi(x)
    st.markdown(mots_colores(toks, chemin, noms), unsafe_allow_html=True)
    post = model.posteriors(x).mean(axis=0)
    k = int(post.argmax())
    titre = noms[k] + (f"  →  catégorie {vers_categorie[k]}" if vers_categorie else "")
    st.success(f"Thème dominant : **{titre}**  ({post[k]:.0%} de la masse a posteriori)")
    st.bar_chart(pd.DataFrame({"P(état | texte) moyenne": post}, index=noms))
    st.caption(f"log P(texte | modèle) = {model.loglik(x):.1f}  (forward)")


# =====================================================================  page
st.title("📰 HMM sur BBC News : supervisé vs Baum-Welch")
st.info("**Avertissement** : textes générés aléatoirement par un modèle statistique (HMM) à des fins pédagogiques. "
        "Ils n'ont aucun sens réel et ne doivent pas être pris pour de vraies informations.")
st.markdown("Un HMM à **5 états cachés** (les thèmes) émet les mots des articles. "
            "**Onglet 1** : on utilise la colonne `category` pour compter π, A, B. "
            "**Onglet 2** : on supprime `category` et l'algorithme de **Baum-Welch** apprend seul π, A, B.")

ong1, ong2, ong3 = st.tabs(["① Supervisé (avec category)", "② Non supervisé (Baum-Welch)", "③ Comparaison"])

# ---------------------------------------------------------------------  ① supervisé
with ong1:
    st.subheader("Apprentissage supervisé : comptage")
    st.latex(r"\pi_k=\frac{N(\text{début}=k)+\kappa}{\sum (\dots)},\quad "
             r"A_{ij}=\frac{N(i\to j)+\kappa}{\sum_j(\dots)},\quad B_{kw}=\frac{N(k,w)+\kappa}{\sum_w(\dots)}")
    if METRICS:
        m = METRICS["supervise"]
        c = st.columns(4)
        c[0].metric("Exactitude (test)", f"{m['acc_test']:.1%}"); c[1].metric("F1 macro", f"{m['f1_macro']:.3f}")
        c[2].metric("Segmentation mot à mot", f"{m['segmentation_mots']:.1%}")
        c[3].metric("Naive Bayes (référence)", f"{m['acc_naive_bayes']:.1%}")
    with st.expander("Paramètres du modèle (π, A, B)", expanded=False):
        bloc_parametres(SUP, CATS)
    bloc_generation(SUP, CATS, "sup")
    st.divider()
    bloc_viterbi(SUP, CATS, "sup")

# ---------------------------------------------------------------------  ② Baum-Welch
with ong2:
    st.subheader("Apprentissage non supervisé : Baum-Welch (EM)")
    st.markdown("Les catégories ne sont **pas** utilisées pour apprendre. Elles servent seulement après coup "
                "pour nommer les états (algorithme hongrois sur le train) et pour mesurer la qualité.")
    choix = st.radio("Modèle", ["Pré-entraîné (train complet, 3 graines)", "Entraîner maintenant (en direct)"],
                     horizontal=True)
    if choix.startswith("Pré"):
        uns, mp = UNS_PRE, MAP_PRE
    else:
        c = st.columns(4)
        K = c[0].slider("Nombre d'états K", 2, 8, 5)
        n_iter = c[1].slider("Itérations max", 3, 40, 15)
        n_docs = c[2].slider("Articles du train utilisés", 200, 1780, 600, 100)
        graine = c[3].number_input("Graine d'initialisation", 0, 1000, 0)
        if st.button("Lancer Baum-Welch", type="primary"):
            Xtr, ytr, _, _ = donnees(vocab)
            Xs, ys = Xtr[:n_docs], ytr[:n_docs]
            barre, zone = st.progress(0.0), st.empty()
            def cb(it, ll):
                barre.progress((it + 1) / n_iter); zone.write(f"itération {it + 1} : log-vraisemblance = {ll:,.0f}")
            m_live = HMM(K, len(vocab)).fit_baum_welch(Xs, n_iter=n_iter, seed=int(graine), callback=cb)
            etats = np.array([m_live.classify(x) for x in Xs])
            mp_live, _ = mapping_etats_categories(etats, ys, K, C)
            mp_live = {k: CATS[v] for k, v in mp_live.items()}
            st.session_state["live"] = (m_live, mp_live)
        if "live" not in st.session_state:
            st.info("Choisissez les réglages puis cliquez sur « Lancer Baum-Welch ».")
            st.stop()
        uns, mp = st.session_state["live"]
    noms = [f"état {k} ({mp[k]})" for k in range(uns.K)]

    if uns.loglik_history:
        fig, ax = plt.subplots(figsize=(7, 2.8))
        ax.plot(range(1, len(uns.loglik_history) + 1), uns.loglik_history, "o-", color=COULEURS[1])
        ax.set_xlabel("itération"); ax.set_ylabel("log-vraisemblance"); ax.grid(alpha=.3)
        ax.set_title("Baum-Welch : la log-vraisemblance augmente à chaque itération", fontsize=10)
        fig.tight_layout(); st.pyplot(fig)

    if choix.startswith("Pré") and METRICS:
        m = METRICS["non_supervise"]
        c = st.columns(5)
        c[0].metric("Exactitude après mapping", f"{m['acc_test']:.1%}"); c[1].metric("ARI", f"{m['ari']:.3f}")
        c[2].metric("NMI", f"{m['nmi']:.3f}"); c[3].metric("Segmentation mot à mot", f"{m['segmentation_mots']:.1%}")
        c[4].metric("Itérations", m["iterations"])
    elif not choix.startswith("Pré"):
        _, _, Xte, yte = donnees(vocab)
        etats = np.array([uns.classify(x) for x in Xte])
        cont = np.zeros((uns.K, C))
        for e, y in zip(etats, yte):
            cont[e, y] += 1
        acc = np.mean([CATS.index(mp[e]) == y for e, y in zip(etats, yte)])
        st.metric("Exactitude sur le test après mapping", f"{acc:.1%}")
        st.pyplot(heatmap(cont, noms, CATS, "Table de contingence sur le test (état × vraie catégorie)", fmt="{:.0f}"))

    with st.expander("Paramètres appris (π, A, B)", expanded=False):
        bloc_parametres(uns, noms)
    bloc_generation(uns, noms, "bw")
    st.divider()
    bloc_viterbi(uns, noms, "bw", vers_categorie=mp)

# ---------------------------------------------------------------------  ③ comparaison
with ong3:
    st.subheader("Comparaison des deux apprentissages")
    if not METRICS:
        st.warning("Lancez d'abord  python -m src.evaluate  pour produire results/metrics.json.")
    else:
        s, u = METRICS["supervise"], METRICS["non_supervise"]
        st.dataframe(pd.DataFrame({
            "Supervisé (comptage)": [f"{s['acc_test']:.1%}", f"{s['f1_macro']:.3f}", f"{s['segmentation_mots']:.1%}",
                                    "oui (category)", f"{s['temps_s']:.2f} s"],
            "Baum-Welch (EM)": [f"{u['acc_test']:.1%}", f"{u['f1_macro']:.3f}", f"{u['segmentation_mots']:.1%}",
                                "non", f"{u['temps_s']:.0f} s"]},
            index=["Exactitude test", "F1 macro", "Segmentation mot à mot", "Étiquettes utilisées",
                   "Temps d'apprentissage"]), use_container_width=True)
        for img, leg in (("results/confusion.png", "Matrices de confusion sur le test"),
                         ("results/segmentation.png", "Viterbi sur 3 articles de test mis bout à bout"),
                         ("results/temperature.png", "Effet de la température sur la génération"),
                         ("results/loglik.png", "Convergence de Baum-Welch (3 initialisations)")):
            if os.path.exists(img):
                st.image(img, caption=leg, use_container_width=True)
