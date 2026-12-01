"""HMM sur les articles BBC News : apprentissage SUPERVISÉ (par comptage) et NON SUPERVISÉ (Baum-Welch).

Modèle commun (un seul HMM à K états cachés) :
    - observations  : les mots de l'article (après nettoyage), codés par des entiers 0..V-1
    - états cachés  : le "thème" qui produit chaque mot
    - pi[k]         = P(état_1 = k)                      probabilités initiales
    - A[i, j]       = P(état_t = j | état_{t-1} = i)      probabilités de transition
    - B[k, w]       = P(mot_t = w | état_t = k)           probabilités d'émission

Supervisé     : la colonne `category` donne l'état de chaque mot -> pi, A, B estimés par COMPTAGE.
Non supervisé : on supprime `category` -> pi, A, B appris par l'algorithme de BAUM-WELCH (EM).
Ensuite, les deux modèles utilisent exactement les mêmes algorithmes : forward-backward, Viterbi, génération.

Aucun code d'interface ici (voir app.py).
"""
import re

import numpy as np
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

SEED = 42
UNK = "<unk>"
STOPWORDS = set(ENGLISH_STOP_WORDS) | {"said", "says", "mr", "mrs", "ms", "year", "years", "just", "like"}


# =====================================================================================  1. DONNÉES
def nettoyer(texte):
    """Minuscules, lettres uniquement, sans mots vides ni mots de moins de 3 lettres -> liste de mots."""
    texte = re.sub(r"[^a-z\s]", " ", str(texte).lower())
    return [m for m in texte.split() if m not in STOPWORDS and len(m) > 2]


def load_data(path="data/bbc-text.csv"):
    """Charge le CSV (colonnes category, text) et ajoute la colonne `tokens` (texte nettoyé)."""
    df = pd.read_csv(path)
    df["tokens"] = df["text"].map(nettoyer)
    return df


def split(df, test_size=0.2):
    """Découpage stratifié par ARTICLE, fait AVANT tout comptage (pas de fuite de données)."""
    return train_test_split(df, test_size=test_size, stratify=df["category"], random_state=SEED)


class Vocab:
    """Dictionnaire mot <-> entier construit sur le TRAIN seulement. Indice 0 = mot inconnu (<unk>)."""

    def __init__(self, token_lists, size=3000):
        compte = Counter(w for toks in token_lists for w in toks)
        self.itos = [UNK] + [w for w, _ in compte.most_common(size)]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens, max_len=None):
        ids = np.array([self.stoi.get(w, 0) for w in tokens], dtype=np.int64)
        return ids[:max_len] if max_len else ids

    def decode(self, ids):
        return [self.itos[i] for i in ids]

    def inconnus(self, tokens):
        return [w for w in tokens if w not in self.stoi]


# =====================================================================================  2. LE MODÈLE HMM
class HMM:
    def __init__(self, n_states, n_words, state_names=None):
        self.K, self.V = n_states, n_words
        self.state_names = state_names or [f"état {k}" for k in range(n_states)]
        self.pi = np.full(self.K, 1.0 / self.K)
        self.A = np.full((self.K, self.K), 1.0 / self.K)
        self.B = np.full((self.K, self.V), 1.0 / self.V)
        self.loglik_history = []

    # ---------------------------------------------------------------- 2a. apprentissage SUPERVISÉ
    def fit_supervised(self, sequences, labels, k=0.1, seed=SEED):
        """Estimation par COMPTAGE (maximum de vraisemblance + lissage add-k).
        sequences : liste de tableaux de mots (entiers) ; labels : l'état (catégorie) de chaque article.
        Tous les mots d'un article reçoivent l'état de sa catégorie.
          pi : fréquence de chaque catégorie en début de séquence
          A  : transitions comptées dans un FLUX d'articles mis bout à bout dans un ordre aléatoire
               (k -> k à l'intérieur d'un article, k -> k' à la frontière entre deux articles)
          B  : fréquence de chaque mot dans chaque catégorie"""
        start, trans, emit = np.zeros(self.K), np.zeros((self.K, self.K)), np.zeros((self.K, self.V))
        for x, y in zip(sequences, labels):
            start[y] += 1
            trans[y, y] += max(len(x) - 1, 0)              # transitions internes à l'article
            np.add.at(emit[y], x, 1)                       # compte chaque mot dans la ligne de l'état y
        ordre = np.random.default_rng(seed).permutation(len(labels))
        for a, b in zip(ordre[:-1], ordre[1:]):           # transitions entre articles consécutifs du flux
            trans[labels[a], labels[b]] += 1
        self.pi = (start + k) / (start + k).sum()
        self.A = (trans + k) / (trans + k).sum(axis=1, keepdims=True)
        self.B = (emit + k) / (emit + k).sum(axis=1, keepdims=True)
        return self

    # ---------------------------------------------------------------- 2b. forward-backward (avec normalisation)
    def forward_backward(self, x):
        """alpha[t, k] = P(état_t = k | x_1..x_t) (normalisé), beta = partie "futur",
        c[t] = facteur de normalisation ; log P(x) = somme des log c[t]."""
        T, K = len(x), self.K
        alpha, c = np.zeros((T, K)), np.zeros(T)
        alpha[0] = self.pi * self.B[:, x[0]]
        c[0] = alpha[0].sum(); alpha[0] /= c[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A) * self.B[:, x[t]]
            c[t] = alpha[t].sum(); alpha[t] /= c[t]
        beta = np.ones((T, K))
        for t in range(T - 2, -1, -1):
            beta[t] = (self.A @ (self.B[:, x[t + 1]] * beta[t + 1])) / c[t + 1]
        return alpha, beta, c

    def loglik(self, x):
        """log P(x | modèle) par l'algorithme forward."""
        return float(np.log(self.forward_backward(x)[2]).sum())

    def posteriors(self, x):
        """gamma[t, k] = P(état_t = k | toute la séquence x)."""
        alpha, beta, _ = self.forward_backward(x)
        g = alpha * beta
        return g / g.sum(axis=1, keepdims=True)

    # ---------------------------------------------------------------- 2c. apprentissage NON SUPERVISÉ : Baum-Welch
    def init_random(self, sequences, seed=SEED, stickiness=0.9):
        """Point de départ de Baum-Welch : pi uniforme, A "collante" (rester dans le même état est probable),
        B = moitié fréquence globale des mots + moitié bruit aléatoire (pour casser la symétrie entre états)."""
        rng = np.random.default_rng(seed)
        self.pi = np.full(self.K, 1.0 / self.K)
        self.A = np.full((self.K, self.K), (1 - stickiness) / (self.K - 1))
        np.fill_diagonal(self.A, stickiness)
        uni = np.bincount(np.concatenate(sequences), minlength=self.V) + 1.0
        uni /= uni.sum()
        self.B = 0.5 * rng.dirichlet(np.ones(self.V), size=self.K) + 0.5 * uni
        self.B /= self.B.sum(axis=1, keepdims=True)
        return self

    def fit_baum_welch(self, sequences, n_iter=20, tol=1e-4, seed=SEED, k=0.01, callback=None):
        """Algorithme EM. À chaque itération :
          E (Expectation) : forward-backward sur chaque article -> gamma (état de chaque mot)
                            et xi (paire d'états de chaque transition), en probabilités "souples"
          M (Maximisation): pi, A, B ré-estimés comme des COMPTES ATTENDUS normalisés
        La log-vraisemblance augmente à chaque itération ; arrêt si le gain relatif < tol."""
        self.init_random(sequences, seed=seed)
        self.loglik_history = []
        for it in range(n_iter):
            pi_num, A_num, B_num, ll = np.zeros(self.K), np.zeros((self.K, self.K)), np.zeros((self.K, self.V)), 0.0
            for x in sequences:                                            # ---------- étape E
                if len(x) < 2:
                    continue
                alpha, beta, c = self.forward_backward(x)
                ll += np.log(c).sum()
                gamma = alpha * beta                                       # (T, K)
                pi_num += gamma[0]
                # xi[t, i, j] = P(état_t = i, état_t+1 = j | x)
                xi = (alpha[:-1, :, None] * self.A[None] *
                      (self.B[:, x[1:]].T * beta[1:])[:, None, :]) / c[1:, None, None]
                A_num += xi.sum(axis=0)
                np.add.at(B_num.T, x, gamma)                               # compte attendu de chaque mot
            self.pi = pi_num / pi_num.sum()                                # ---------- étape M
            self.A = A_num / A_num.sum(axis=1, keepdims=True)
            self.B = (B_num + k) / (B_num + k).sum(axis=1, keepdims=True)
            self.loglik_history.append(float(ll))
            if callback:
                callback(it, ll)
            if it > 0 and abs(ll - self.loglik_history[-2]) < tol * abs(ll):
                break
        return self

    # ---------------------------------------------------------------- 2d. Viterbi
    def viterbi(self, x):
        """Séquence d'états la plus probable (programmation dynamique en LOG pour éviter les underflows)."""
        T = len(x)
        if T == 0:
            return np.array([], dtype=int)
        lA, lB = np.log(self.A), np.log(self.B)
        delta = np.log(self.pi) + lB[:, x[0]]
        back = np.zeros((T, self.K), dtype=int) #back est la matrice de rétro-pointeurs qui mémorisera les choix optimaux.
        for t in range(1, T):
            scores = delta[:, None] + lA                   # scores[i, j] : venir de i pour aller en j
            back[t] = scores.argmax(axis=0)
            delta = scores.max(axis=0) + lB[:, x[t]]
        path = np.zeros(T, dtype=int)
        path[-1] = delta.argmax()
        for t in range(T - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        return path

    def classify(self, x):
        """État dominant d'un article = argmax de la somme des probabilités a posteriori (gamma)."""
        return int(self.posteriors(x).sum(axis=0).argmax())

    # ---------------------------------------------------------------- 2e. génération avec température
    @staticmethod
    def _tempere(p, temperature):
        """p^(1/T) renormalisé : T < 1 accentue les choix probables, T > 1 aplatit (plus de chaos)."""
        q = np.power(p, 1.0 / temperature)
        return q / q.sum()

    def sample(self, n_words, rng, temperature=1.0, start_state=None, allow_unk=False):
        """Tire d'abord un état, puis un mot selon B[état], puis l'état suivant selon A[état], etc."""
        states, words = [], []
        s = start_state if start_state is not None else rng.choice(self.K, p=self._tempere(self.pi, temperature))
        for t in range(n_words):
            if t > 0:
                s = rng.choice(self.K, p=self._tempere(self.A[s], temperature))
            pw = self.B[s].copy()
            if not allow_unk:
                pw[0] = 0.0                                # on n'écrit pas le jeton <unk>
            words.append(int(rng.choice(self.V, p=self._tempere(pw / pw.sum(), temperature))))
            states.append(int(s))
        return words, states

    def top_words(self, vocab, n=12):
        return [[vocab.itos[i] for i in self.B[k].argsort()[::-1] if i != 0][:n] for k in range(self.K)]

    # ---------------------------------------------------------------- sauvegarde
    def save(self, path):
        np.savez_compressed(path, pi=self.pi, A=self.A, B=self.B, names=np.array(self.state_names),
                            ll=np.array(self.loglik_history))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        m = cls(d["A"].shape[0], d["B"].shape[1], [str(s) for s in d["names"]])
        m.pi, m.A, m.B, m.loglik_history = d["pi"], d["A"], d["B"], list(d["ll"])
        return m


# =====================================================================================  3. OUTILS D'ÉVALUATION
def mapping_etats_categories(pred_states, labels, K, C):
    """Baum-Welch numérote ses états au hasard. Pour comparer avec les vraies catégories, on associe
    chaque état à une catégorie (algorithme hongrois sur la table de contingence, calculé sur le TRAIN)."""
    from scipy.optimize import linear_sum_assignment
    M = np.zeros((K, C))
    for p, y in zip(pred_states, labels):
        M[p, y] += 1
    lignes, cols = linear_sum_assignment(-M)
    mp = {int(r): int(c) for r, c in zip(lignes, cols)}
    for k in range(K):                                     # si K > C : état restant -> catégorie majoritaire
        mp.setdefault(k, int(M[k].argmax()))
    return mp, M


def flux_test(sequences, labels, n_flux=200, n_articles=3, seed=SEED):
    """Crée des flux de n_articles articles de test mis bout à bout, avec la catégorie VRAIE de chaque mot :
    sert à mesurer la segmentation mot par mot par Viterbi."""
    rng = np.random.default_rng(seed)
    flux = []
    for _ in range(n_flux):
        ids = rng.choice(len(sequences), size=n_articles, replace=False)
        x = np.concatenate([sequences[i] for i in ids])
        y = np.concatenate([np.full(len(sequences[i]), labels[i]) for i in ids])
        flux.append((x, y))
    return flux


def metriques_generation(textes, etats, classifieur, mapping, train_bigrams):
    """textes : listes de mots (entiers) générés ; etats : états qui les ont générés.
       - cohérence : le classifieur supervisé retrouve la catégorie de l'état majoritaire
       - distinct-2 : bigrammes différents / bigrammes générés (diversité)
       - nouveauté : part des bigrammes générés jamais vus dans le train"""
    coh, bigs = [], []
    for w, s in zip(textes, etats):
        cible = mapping[Counter(s).most_common(1)[0][0]]
        coh.append(classifieur.classify(np.array(w)) == cible)
        bigs += list(zip(w[:-1], w[1:]))
    return {"coherence": float(np.mean(coh)),
            "distinct2": len(set(bigs)) / max(len(bigs), 1),
            "nouveaute": float(np.mean([b not in train_bigrams for b in bigs])) if bigs else 0.0}
