# Maze RL Explorer

Génération, visualisation et résolution de labyrinthes aléatoires par algorithmes classiques et apprentissage par renforcement.

---

## Approches implémentées

**Algorithmes classiques**
- **BFS** (Breadth-First Search) — garantit le chemin le plus court, explore beaucoup de nœuds
- **DFS** (Depth-First Search) — rapide, ne garantit pas l'optimalité
- **A\*** — heuristique (distance de Manhattan), optimal et efficace

**Agents RL (apprentissage par renforcement)**
- **DQN** — Dueling Double DQN avec action masking, Prioritized Experience Replay, soft target updates (Polyak τ=0.005), N-step returns (N=3)
- **PPO** — Proximal Policy Optimization, politique stochastique avec acteur/critique, GAE, clipping surrogate

Les deux agents utilisent un état de **38 features** : 13 features globales (indicateurs de murs, delta BFS, visites) + une fenêtre locale **5×5** autour de l'agent pour la conscience spatiale.

---

## Fonctionnalités

**Génération de labyrinthe**
- Labyrinthes parfaits générés par DFS backtracking
- Tailles : Petit (11×11) → Très grand (41×41), ou taille libre
- Départ et sortie aléatoires
- Mode dynamique : murs qui évoluent en cours de résolution
  - Stratégie *aléatoire* : ouverture/fermeture de passages au hasard
  - Stratégie *portes cycliques* : couloirs qui s'ouvrent et se ferment périodiquement

**Algorithmes classiques**
- Visualisation pas-à-pas de l'exploration
- Affichage du chemin solution
- Compatible mode dynamique (résolution sur grille mutée)

**Agent RL**
- Choix de l'algorithme : DQN ou PPO
- Curriculum learning : 5×5 → taille cible progressivement
- Sauvegarde automatique du meilleur modèle (`maze_agent.pt` / `maze_agent_ppo.pt`)
- Chargement automatique au démarrage
- Courbe d'apprentissage en temps réel (reward + taux de succès)

**Benchmark avancé**
- Compare BFS / DFS / A\* / agent RL sur plusieurs tailles simultanément
- Métriques : temps d'exécution, mémoire de pointe, longueur du chemin, nœuds explorés, taux de réussite, optimalité
- Graphiques matplotlib avec intervalles de confiance (mean ± std)
- Export PNG / PDF / SVG

---

## Installation

```bash
pip install numpy torch matplotlib
```

Tkinter est inclus avec Python sur Windows et macOS.

**Lancer le programme :**
```bash
python main.py
```

---

## Structure du projet

```
Maze_Generation_and_Solver/
├── main.py          — Interface graphique (Tkinter)
├── agent.py         — Agents RL : DQN, PPO, MazeEnv, RLConfig
├── core.py          — Génération de labyrinthe, BFS, DFS, A*
├── benchmark.py     — Benchmark comparatif multi-algorithmes
├── requirements.txt
├── maze_agent.pt         — Modèle DQN sauvegardé
└── maze_agent_ppo.pt     — Modèle PPO sauvegardé
```

---

## Remarques

- Plus la taille du labyrinthe est grande, plus l'entraînement est long.
- Le mode dynamique avec *portes cycliques* est le scénario le plus difficile pour les algorithmes classiques — c'est là que PPO montre son avantage.
