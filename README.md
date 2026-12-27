# MTH2321 — Mathématiques pour l'IA — Graded Homework

Master EPL — Université de Lomé / UTBM — Enseignant : Fabrice Lauri

**Équipe** : d'ALMEIDA Ayité Hyacinthe Junior, AREGBA-TISSOU Tchokoute Ulrich

Ce dépôt contient le code Python et le rapport LaTeX du devoir noté, composé de deux problèmes :

1. **Apprentissage supervisé** : classification sur le jeu de données UCI
   [Post-Operative Patient](https://archive.ics.uci.edu/dataset/82/post+operative+patient),
   comparaison d'une régression logistique multi-classe et d'un réseau de neurones profond (DNN) sur 10 runs.
2. **Apprentissage par renforcement** : formalisation du problème du Taxi (Dietterich, 2000) en MDP,
   résolution par **Q-Iteration** et **Q-Learning** (différents γ et α), comparaison des politiques
   (retours et temps de calcul).

## Arborescence

```
.
├── data/                 # jeu de données UCI
├── src/
│   ├── common/           # utilitaires partagés (chemins, graines aléatoires)
│   ├── supervised/       # Problème 1 : données, modèles, protocole expérimental
│   └── rl/               # Problème 2 : MDP Taxi, Q-Iteration, Q-Learning, évaluation
├── scripts/              # points d'entrée exécutables
├── tests/                # tests automatiques (pytest)
├── results/
│   ├── figures/          # figures générées (incluses dans le rapport)
│   └── tables/           # tableaux générés (.csv / .tex)
└── report/               # rapport LaTeX (main.tex + sections/)
```

## Installation

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate   |   Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

Les commandes sont à lancer depuis la racine du projet :

```bash
python -m scripts.run_supervised   # Problème 1
python -m scripts.run_rl           # Problème 2
python -m pytest                   # tests du MDP Taxi
```

## Notebook

`MTH2321_Projet.ipynb` (à la racine) regroupe tout le travail, dans le même ordre que le rapport : il appelle
les modules de `src/` et affiche les mêmes tableaux et figures, commentés. À ouvrir depuis la racine du projet.

## Rapport

```bash
cd report
latexmk -pdf -outdir=build main.tex
```

Le PDF est produit dans `report/build/main.pdf`.
