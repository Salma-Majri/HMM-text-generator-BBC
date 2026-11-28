"""Évaluation complète : HMM supervisé vs HMM non supervisé (Baum-Welch) sur BBC News.

Lancer depuis la racine du projet :   python -m src.evaluate
Écrit : results/metrics.json, results/*.png, models/hmm_sup.npz, models/hmm_unsup.npz
"""
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix, f1_score,
                             normalized_mutual_info_score)
from sklearn.naive_bayes import MultinomialNB

from src.pipeline import (HMM, SEED, Vocab, flux_test, load_data, mapping_etats_categories,
                          metriques_generation, split)

VOCAB_SIZE, MAX_LEN, N_RESTARTS, N_ITER = 3000, 200, 3, 30
COULEURS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860", "#DA8BC3"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def main():
    os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)
    R = {}                                                                     # tout ce qui va dans metrics.json

    # ------------------------------------------------------------------ données
    df = load_data()
    train, test = split(df)
    cats = sorted(df["category"].unique()); C = len(cats)
    vocab = Vocab(train["tokens"], size=VOCAB_SIZE)
    Xtr = [vocab.encode(t, MAX_LEN) for t in train["tokens"]]
    Xte = [vocab.encode(t, MAX_LEN) for t in test["tokens"]]
    ytr = train["category"].map(cats.index).values
    yte = test["category"].map(cats.index).values
    tous = np.concatenate(Xtr)
    R["donnees"] = {"n_articles": len(df), "n_train": len(train), "n_test": len(test), "categories": cats,
                    "par_categorie": df["category"].value_counts().reindex(cats).astype(int).tolist(),
                    "mots_bruts_moy": float(df["text"].str.split().str.len().mean()),
                    "mots_nettoyes_moy": float(df["tokens"].str.len().mean()),
                    "vocab_complet": int(len({w for t in train["tokens"] for w in t})),
                    "vocab": len(vocab), "couverture_vocab": float((tous != 0).mean()),
                    "tokens_train": int(len(tous)),
                    "oov_test": float((np.concatenate(Xte) == 0).mean())}
    print("Données :", R["donnees"])

    # ------------------------------------------------------------------ 1) SUPERVISÉ
    t0 = time.time()
    sup = HMM(C, len(vocab), cats).fit_supervised(Xtr, ytr)
    t_sup = time.time() - t0
    pred_sup = np.array([sup.classify(x) for x in Xte])
    vit_sup = np.array([np.bincount(sup.viterbi(x), minlength=C).argmax() for x in Xte])
    flux = flux_test(Xte, yte)
    seg_sup = np.mean(np.concatenate([sup.viterbi(x) == y for x, y in flux]))
    # référence : Naive Bayes multinomial sur les mêmes mots
    def bow(X):
        M = np.zeros((len(X), len(vocab)))
        for i, x in enumerate(X):
            np.add.at(M[i], x, 1)
        return M
    nb = MultinomialNB(alpha=0.1).fit(bow(Xtr), ytr)
    acc_nb = accuracy_score(yte, nb.predict(bow(Xte)))
    R["supervise"] = {"acc_test": accuracy_score(yte, pred_sup), "f1_macro": f1_score(yte, pred_sup, average="macro"),
                      "acc_viterbi_majorite": accuracy_score(yte, vit_sup), "segmentation_mots": float(seg_sup),
                      "acc_naive_bayes": float(acc_nb), "temps_s": t_sup,
                      "A": sup.A.tolist(), "pi": sup.pi.tolist(), "top_mots": sup.top_words(vocab),
                      "confusion": confusion_matrix(yte, pred_sup).tolist()}
    sup.save("models/hmm_sup.npz")
    print(f"Supervisé : acc={R['supervise']['acc_test']:.3f}  segmentation={seg_sup:.3f}  NB={acc_nb:.3f}")

    # ------------------------------------------------------------------ 2) NON SUPERVISÉ (Baum-Welch)
    essais = []
    for s in range(N_RESTARTS):
        t0 = time.time()
        m = HMM(C, len(vocab)).fit_baum_welch(Xtr, n_iter=N_ITER, seed=s)
        essais.append((m.loglik_history[-1], s, m, time.time() - t0))
        print(f"  Baum-Welch graine {s} : {len(m.loglik_history)} itérations, logL final = {m.loglik_history[-1]:.0f}")
    essais.sort(key=lambda e: -e[0])
    ll_best, seed_best, uns, t_uns = essais[0]
    etats_tr = np.array([uns.classify(x) for x in Xtr])
    mp, M = mapping_etats_categories(etats_tr, ytr, uns.K, C)                  # mapping appris sur le TRAIN
    uns.state_names = [f"état {k} ({cats[mp[k]]})" for k in range(uns.K)]
    etats_te = np.array([uns.classify(x) for x in Xte])
    pred_uns = np.array([mp[e] for e in etats_te])
    seg_uns = np.mean(np.concatenate([np.array([mp[e] for e in uns.viterbi(x)]) == y for x, y in flux]))
    R["non_supervise"] = {"acc_test": accuracy_score(yte, pred_uns), "f1_macro": f1_score(yte, pred_uns, average="macro"),
                          "ari": adjusted_rand_score(yte, etats_te), "nmi": normalized_mutual_info_score(yte, etats_te),
                          "segmentation_mots": float(seg_uns), "mapping": {str(k): cats[v] for k, v in mp.items()},
                          "graine": seed_best, "iterations": len(uns.loglik_history), "temps_s": t_uns,
                          "loglik": {str(s): m.loglik_history for _, s, m, _ in essais},
                          "A": uns.A.tolist(), "pi": uns.pi.tolist(), "top_mots": uns.top_words(vocab),
                          "contingence_train": M.astype(int).tolist(),
                          "confusion": confusion_matrix(yte, pred_uns, labels=range(C)).tolist()}
    uns.save("models/hmm_unsup.npz")
    json.dump({"itos": vocab.itos, "categories": cats, "mapping": {str(k): v for k, v in mp.items()}},
              open("models/vocab.json", "w"))
    print(f"Non supervisé : acc={R['non_supervise']['acc_test']:.3f} ARI={R['non_supervise']['ari']:.3f} "
          f"NMI={R['non_supervise']['nmi']:.3f} segmentation={seg_uns:.3f}")

    # ------------------------------------------------------------------ 3) GÉNÉRATION et température
    train_bigrams = {b for x in Xtr for b in zip(x[:-1].tolist(), x[1:].tolist())}
    ident = {k: k for k in range(C)}
    R["generation"] = {}
    for nom, mod, mpp in (("supervise", sup, ident), ("non_supervise", uns, mp)):
        R["generation"][nom] = {}
        for T in (0.5, 1.0, 1.5, 2.5):
            rng = np.random.default_rng(SEED)
            echant = [mod.sample(15, rng, T) for _ in range(300)]
            R["generation"][nom][str(T)] = metriques_generation([w for w, _ in echant], [s for _, s in echant],
                                                                sup, mpp, train_bigrams)
    exemples = {}
    for nom, mod, mpp in (("supervise", sup, ident), ("non_supervise", uns, mp)):
        rng = np.random.default_rng(7)
        exemples[nom] = []
        for T in (0.5, 1.0, 2.5):
            w, s = mod.sample(12, rng, T)
            exemples[nom].append({"T": T, "mots": vocab.decode(w), "etats": s,
                                  "categorie_predite": cats[sup.classify(np.array(w))]})
    R["exemples_generation"] = exemples
    print("Génération :", json.dumps(R["generation"], indent=1))

    # ------------------------------------------------------------------ 4) figures
    # (a) données
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    ax[0].bar(cats, R["donnees"]["par_categorie"], color=COULEURS[:C])
    for i, v in enumerate(R["donnees"]["par_categorie"]):
        ax[0].text(i, v + 5, str(v), ha="center")
    ax[0].set_title("Articles par catégorie"); ax[0].tick_params(axis="x", rotation=20)
    lens = df["tokens"].str.len()
    ax[1].hist(lens, bins=60, color=COULEURS[0], alpha=.8); ax[1].axvline(MAX_LEN, color="red", ls="--")
    ax[1].text(MAX_LEN + 10, ax[1].get_ylim()[1] * .8, f"max_len = {MAX_LEN}", color="red")
    ax[1].set_title("Longueur des articles après nettoyage (mots)"); ax[1].set_xlim(0, 1000)
    fig.tight_layout(); fig.savefig("results/donnees.png", dpi=170); plt.close(fig)

    # (b) matrices de confusion
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for a, (titre, cm) in zip(axes, (("Supervisé (comptage)", R["supervise"]["confusion"]),
                                    ("Non supervisé (Baum-Welch)", R["non_supervise"]["confusion"]))):
        cm = np.array(cm); a.imshow(cm, cmap="Blues")
        for i in range(C):
            for j in range(C):
                a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        a.set_xticks(range(C)); a.set_xticklabels(cats, rotation=30); a.set_yticks(range(C)); a.set_yticklabels(cats)
        a.set_xlabel("prédit"); a.set_ylabel("vrai"); a.set_title(titre, fontweight="bold")
        a.spines[:].set_visible(False)
    fig.tight_layout(); fig.savefig("results/confusion.png", dpi=170); plt.close(fig)

    # (c) log-vraisemblance de Baum-Welch
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for _, s, m, _ in sorted(essais, key=lambda e: e[1]):
        ax.plot(range(1, len(m.loglik_history) + 1), m.loglik_history, "o-", ms=3,
                lw=2.5 if s == seed_best else 1.2, label=f"graine {s}" + ("  (retenue)" if s == seed_best else ""))
    ax.set_xlabel("itération"); ax.set_ylabel("log-vraisemblance du train"); ax.grid(alpha=.3); ax.legend()
    ax.set_title("Baum-Welch : la log-vraisemblance augmente à chaque itération", fontweight="bold")
    fig.tight_layout(); fig.savefig("results/loglik.png", dpi=170); plt.close(fig)

    # (d) matrices de transition
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for a, (titre, A, noms) in zip(axes, (("A supervisée", sup.A, cats),
                                          ("A apprise par Baum-Welch", uns.A, [f"{k}\n{cats[mp[k]]}" for k in range(C)]))):
        a.imshow(np.log10(A), cmap="viridis")
        for i in range(C):
            for j in range(C):
                a.text(j, i, f"{A[i, j]:.3f}", ha="center", va="center", fontsize=8,
                       color="black" if i == j else "white")
        a.set_xticks(range(C)); a.set_xticklabels(noms, fontsize=8); a.set_yticks(range(C)); a.set_yticklabels(noms, fontsize=8)
        a.set_title(titre + "  (couleur = log10)", fontweight="bold"); a.spines[:].set_visible(False)
    fig.tight_layout(); fig.savefig("results/transitions.png", dpi=170); plt.close(fig)

    # (e) température
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    Ts = [0.5, 1.0, 1.5, 2.5]
    for a, (cle, titre) in zip(axes, (("coherence", "Cohérence thématique"), ("distinct2", "Distinct-2 (diversité)"),
                                      ("nouveaute", "Nouveauté des bigrammes"))):
        for nom, lab, c in (("supervise", "supervisé", COULEURS[0]), ("non_supervise", "Baum-Welch", COULEURS[1])):
            a.plot(Ts, [R["generation"][nom][str(T)][cle] for T in Ts], "o-", color=c, lw=2, label=lab)
        a.set_title(titre, fontweight="bold"); a.set_xlabel("température"); a.set_ylim(0, 1.05); a.grid(alpha=.3)
    axes[0].legend()
    fig.tight_layout(); fig.savefig("results/temperature.png", dpi=170); plt.close(fig)

    # (f) segmentation d'un flux de 3 articles
    x, y = flux[0]
    vs, vu = sup.viterbi(x), np.array([mp[e] for e in uns.viterbi(x)])
    fig, ax = plt.subplots(figsize=(12, 2.6))
    for row, (lab, seq) in enumerate((("vraie catégorie", y), ("Viterbi supervisé", vs), ("Viterbi Baum-Welch", vu))):
        for t, s in enumerate(seq):
            ax.add_patch(plt.Rectangle((t, 2 - row), 1, 0.8, color=COULEURS[s]))
    ax.set_xlim(0, len(x)); ax.set_ylim(-0.1, 2.9)
    ax.set_yticks([2.4, 1.4, 0.4]); ax.set_yticklabels(["vraie catégorie", "Viterbi supervisé", "Viterbi Baum-Welch"])
    ax.set_xlabel("position du mot dans le flux (3 articles de test mis bout à bout)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COULEURS[k]) for k in range(C)], labels=cats,
              ncol=C, loc="upper center", bbox_to_anchor=(0.5, 1.35), fontsize=8, frameon=False)
    ax.spines[:].set_visible(False)
    fig.tight_layout(); fig.savefig("results/segmentation.png", dpi=170); plt.close(fig)
    R["segmentation_exemple"] = {"vrai": [cats[i] for i in sorted(set(y), key=list(y).index)], "longueur": int(len(x))}

    json.dump(R, open("results/metrics.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\nÉcrit : results/metrics.json, results/*.png, models/*.npz")


if __name__ == "__main__":
    main()
