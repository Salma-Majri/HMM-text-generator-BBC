# HMM sur BBC News : supervisé vs Baum-Welch

Générateur de texte et étiqueteur de thèmes à base de modèle de Markov caché (HMM), appris de deux façons sur
`data/bbc-text.csv` (2225 articles, 5 catégories) :

1. **Supervisé** : la colonne `category` donne l'état de chaque mot, et π, A, B sont estimés par comptage.
2. **Non supervisé** : on supprime `category`, et π, A, B sont appris par **Baum-Welch** (EM).

## Structure
```
data/bbc-text.csv        données
src/pipeline.py          nettoyage, vocabulaire, classe HMM (comptage, forward-backward, Baum-Welch, Viterbi, génération)
src/evaluate.py          évaluation complète -> results/metrics.json, results/*.png, models/*.npz
app.py                   application Streamlit (3 onglets : supervisé, Baum-Welch, comparaison)
models/                  modèles pré-entraînés (chargés par l'application)
results/                 métriques et figures
```

## Lancer en local
```bash
pip install -r requirements.txt
python -m src.evaluate        # ~2 min : entraîne les deux modèles, écrit models/ et results/
streamlit run app.py
```

## Déployer sur Streamlit Community Cloud
1. Pousser tout le dossier (y compris `models/`, `results/` et `data/`) sur un dépôt GitHub public.
2. Sur share.streamlit.io : New app, choisir le dépôt, la branche et `app.py`, puis Deploy.

## Résultats (test, 445 articles)
| | Supervisé | Baum-Welch |
|---|---|---|
| Exactitude | 96.9 % | 95.1 % (après mapping hongrois) |
| Segmentation mot à mot (3 articles enchaînés) | 95.3 % | 92.4 % |
| ARI / NMI | — | 0.882 / 0.869 |
