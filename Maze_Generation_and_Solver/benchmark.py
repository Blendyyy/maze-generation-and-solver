"""
benchmark.py — Benchmark comparatif des algorithmes de résolution de labyrinthe
================================================================================
Compare BFS, DFS, A* et DQN sur plusieurs tailles de labyrinthe.
Métriques disponibles :
  - Temps d'exécution (ms)
  - Mémoire de pointe (KB)
  - Longueur du chemin (pas)
  - Nœuds explorés
  - Taux de réussite (%)
  - Optimalité (ratio chemin / chemin optimal BFS)
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import tracemalloc
import time
import random
import copy
from collections import deque
from heapq import heappush, heappop

import numpy as np

try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    MPL_OK = True
except ImportError:
    MPL_OK = False

# Réutilise les fonctions de main.py
from core import generate_maze, bfs, dfs, astar
from agent import DQNAgent, PPOAgent, MazeEnv
import agent as _agent_mod

# ── Comptabilité honnête du travail caché de l'agent RL ───────────────
# MazeEnv recalcule un BFS complet du labyrinthe (bfs_distance_map) à
# l'initialisation ET à chaque mutation, pour fabriquer les features
# delta/bfs_frac de l'état. Ce BFS est un VRAI coût de calcul, du même
# ordre qu'une replanification classique. On l'intercepte ici pour le
# compter et le facturer à l'agent dans la métrique « nœuds explorés ».
_BFS_NODE_COUNTER = {"n": 0}
_orig_bfs_distance_map = _agent_mod.bfs_distance_map


def _counting_bfs_distance_map(grid, goal):
    d = _orig_bfs_distance_map(grid, goal)
    _BFS_NODE_COUNTER["n"] += len(d)   # nœuds atteints par ce BFS interne
    return d


_agent_mod.bfs_distance_map = _counting_bfs_distance_map


# ══════════════════════════════════════════════════════════════
#  CONSTANTES
# ══════════════════════════════════════════════════════════════

ALGO_COLORS = {
    "BFS": "#00b4d8",
    "DFS": "#f77f00",
    "A*":  "#a855f7",
    "DQN": "#e94560",
    "PPO": "#ffb703",
}

METRICS = {
    "Temps (ms)":          "time_ms",
    "Mémoire (KB)":        "memory_kb",
    "Longueur du chemin":  "path_len",
    "Nœuds explorés":      "explored",
    "Taux de réussite (%)":"success_rate",
    "Optimalité (ratio)":  "optimality",
}

METRIC_LABELS = {
    "time_ms":      "Temps d'exécution (ms)",
    "memory_kb":    "Mémoire de pointe (KB)",
    "path_len":     "Longueur du chemin (pas)",
    "explored":     "Nœuds explorés",
    "success_rate": "Taux de réussite (%)",
    "optimality":   "Optimalité (ratio vs BFS optimal, 1 = parfait)",
}

DEFAULT_SIZES   = [5, 11, 21, 31, 41]
DEFAULT_RUNS    = 15

# Correspondance (delta_ligne, delta_col) -> indice d'action de MazeEnv
# MazeEnv.ACTIONS = [(0,-1),(0,1),(-1,0),(1,0)] = gauche, droite, haut, bas
_ACTION_OF = {(0, -1): 0, (0, 1): 1, (-1, 0): 2, (1, 0): 3}


# ══════════════════════════════════════════════════════════════
#  RUNNERS (mesure d'une seule exécution)
# ══════════════════════════════════════════════════════════════
#
#  Équité du mode dynamique
#  ------------------------
#  Les algos classiques et l'agent RL doivent affronter EXACTEMENT le même
#  problème. On fait donc jouer les algos classiques comme des AGENTS dans le
#  même MazeEnv que l'agent RL : le labyrinthe mute en direct pendant la
#  navigation (toutes les MUTATE_INTERVAL pas), même budget de pas, aucun
#  redémarrage gratuit. L'algo replanifie depuis sa position courante chaque
#  fois que le monde change ou qu'un mur lui barre la route.

def _any_free_action(env):
    """Renvoie une action menant à un voisin libre, ou None si l'agent est muré."""
    r, c = env.pos
    for (dr, dc), a in _ACTION_OF.items():
        nr, nc = r + dr, c + dc
        if 0 <= nr < env.H and 0 <= nc < env.W and env.grid[nr][nc] == 1:
            return a
    return None


def _run_classic_dynamic_live(algo_fn, grid, start, goal, mutation_strategy="random"):
    """
    Fait jouer un algo classique comme un agent dans un labyrinthe qui mute en
    direct (même MazeEnv que l'agent RL). Replanifie à chaque mutation ou blocage.

    Retourne (success, steps_walked, total_expanded) :
      - steps_walked  : pas réellement marchés jusqu'au goal (None si échec)
      - total_expanded: somme des nœuds étendus sur TOUTES les replanifications
    """
    g   = copy.deepcopy(grid)          # MazeEnv mute la grille en place
    env = MazeEnv(g, start, goal, dynamic=True, mutation_strategy=mutation_strategy)
    env.reset()

    total_expanded = 0
    steps          = 0
    plan           = []        # cellules restant à parcourir (sans la position courante)
    need_replan    = True

    while steps < env.MAX_STEPS:
        if env.pos == env.goal:
            break

        if need_replan or not plan:
            path, visited   = algo_fn(env.grid, env.pos, env.goal)
            total_expanded += len(visited)
            if not path or len(path) < 2:
                # Goal momentanément inaccessible (mutation) : on avance d'un pas
                # pour laisser le monde évoluer, puis on replanifie.
                action = _any_free_action(env)
                if action is None:
                    break
                env.step(action)
                steps      += 1
                need_replan = True
                continue
            plan        = path[1:]
            need_replan = False

        next_cell = plan[0]
        delta     = (next_cell[0] - env.pos[0], next_cell[1] - env.pos[1])
        action    = _ACTION_OF.get(delta)
        if action is None:
            need_replan = True
            continue

        env.step(action)
        steps += 1

        if env.pos == next_cell:
            plan.pop(0)
        else:
            need_replan = True       # mur apparu sur le chemin prévu

        if env._last_mutations:
            need_replan = True       # le monde a changé : le plan est périmé

    success = (env.pos == env.goal)
    return success, (steps if success else None), total_expanded


def _run_classic(algo_fn, grid, start, goal, dynamic=False, mutation_strategy="random"):
    """
    Lance un algo classique et retourne un dict de métriques.
    Statique : une recherche sur la grille figée.
    Dynamique : navigation pas-à-pas avec replanification dans un monde qui mute
                (mêmes règles que l'agent RL).
    """
    tracemalloc.start()
    t0 = time.perf_counter()

    if dynamic:
        success, path_len, explored = _run_classic_dynamic_live(
            algo_fn, grid, start, goal, mutation_strategy)
    else:
        g = copy.deepcopy(grid)
        path, visited = algo_fn(g, start, goal)
        success  = path is not None
        path_len = len(path) - 1 if success else None
        explored = len(visited)

    elapsed_ms = (time.perf_counter() - t0) * 1000
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "success":    success,
        "path_len":   path_len,
        "explored":   explored,
        "time_ms":    elapsed_ms,
        "memory_kb":  peak / 1024,
    }


def _run_dqn(agent, grid, start, goal, dynamic=False, mutation_strategy="random"):
    """Lance l'agent RL en mode greedy et retourne les métriques."""
    grid  = copy.deepcopy(grid)        # MazeEnv mute la grille en place

    _BFS_NODE_COUNTER["n"] = 0          # compte le BFS interne de l'env (état RL)
    tracemalloc.start()
    t0 = time.perf_counter()

    env   = MazeEnv(grid, start, goal, dynamic=dynamic,
                    mutation_strategy=mutation_strategy)
    state = env.reset()

    steps    = 0
    explored = {start}
    for _ in range(env.MAX_STEPS):
        action = agent.act(state, greedy=True)
        state, _, done = env.step(action)
        explored.add(env.pos)
        steps += 1
        if done:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Nœuds explorés HONNÊTES : cases parcourues + tout le BFS que l'env a
    # recalculé pour fabriquer l'état de l'agent (init + chaque mutation).
    explored_honest = len(explored) + _BFS_NODE_COUNTER["n"]

    success   = (env.pos == env.goal)
    return {
        "success":   success,
        "path_len":  steps if success else None,
        "explored":  explored_honest,
        "time_ms":   elapsed_ms,
        "memory_kb": peak / 1024,
    }


# ══════════════════════════════════════════════════════════════
#  AGRÉGATION DES MÉTRIQUES
# ══════════════════════════════════════════════════════════════

def _aggregate(results_list):
    """
    results_list : liste de dicts issus de _run_classic / _run_dqn
    Retourne mean ± std pour chaque métrique, success_rate en %.
    """
    n         = len(results_list)
    successes = [r for r in results_list if r["success"]]
    rate      = len(successes) / n * 100

    def _mean_std(key, subset=None):
        vals = [r[key] for r in (subset or results_list) if r[key] is not None]
        if not vals:
            return float("nan"), 0.0
        return float(np.mean(vals)), float(np.std(vals))

    time_m,   time_s   = _mean_std("time_ms")
    mem_m,    mem_s    = _mean_std("memory_kb")
    expl_m,   expl_s   = _mean_std("explored")
    plen_m,   plen_s   = _mean_std("path_len", successes)
    opt_m,    opt_s    = _mean_std("optimality", successes)

    return {
        "success_rate": (rate, 0.0),
        "time_ms":      (time_m,  time_s),
        "memory_kb":    (mem_m,   mem_s),
        "explored":     (expl_m,  expl_s),
        "path_len":     (plen_m,  plen_s),
        # Optimalité agrégée sur les runs réussis. Vaut NaN en mode dynamique
        # (optimalité non définie : la grille change pendant la résolution).
        "optimality":   (opt_m,   opt_s),
    }


# ══════════════════════════════════════════════════════════════
#  RUNNER PRINCIPAL
# ══════════════════════════════════════════════════════════════

def run_benchmark(sizes, n_runs, dynamic, agent, progress_cb=None,
                  mutation_strategy="random"):
    """
    Exécute le benchmark complet.

    Paramètres
    ----------
    sizes              : liste d'entiers (taille en cellules, ex. [5, 11, 21])
    n_runs             : nombre de labyrinthes indépendants par taille
    dynamic            : bool — mode dynamique
    agent              : DQNAgent/PPOAgent ou None (RL skippé si None)
    progress_cb        : callable(done, total) — feedback de progression
    mutation_strategy  : "random" ou "door_cycle"

    Retourne
    --------
    dict { size -> { algo -> { metric -> (mean, std) } } }
    """
    algos = ["BFS", "DFS", "A*"]
    rl_label = None
    if agent is not None:
        rl_label = "PPO" if isinstance(agent, PPOAgent) else "DQN"
        algos.append(rl_label)

    total_steps = len(sizes) * n_runs * len(algos)
    done        = 0

    data = {}
    for size in sizes:
        data[size] = {a: [] for a in algos}
        for _ in range(n_runs):
            grid, start, goal = generate_maze(size, size)

            # BFS référence pour optimalité (None si labyrinthe insoluble)
            try:
                bfs_path, _ = bfs(copy.deepcopy(grid), start, goal)
                bfs_optimal = (len(bfs_path) - 1) if bfs_path else None
            except Exception:
                bfs_optimal = None

            for algo in algos:
                if algo == "BFS":
                    r = _run_classic(bfs, grid, start, goal, dynamic, mutation_strategy)
                elif algo == "DFS":
                    r = _run_classic(dfs, grid, start, goal, dynamic, mutation_strategy)
                elif algo == "A*":
                    r = _run_classic(astar, grid, start, goal, dynamic, mutation_strategy)
                else:  # RL agent (DQN ou PPO)
                    r = _run_dqn(agent, grid, start, goal, dynamic, mutation_strategy)

                # Optimalité : ratio path_len / bfs_optimal (1 = parfait).
                # En mode dynamique le labyrinthe change pendant la résolution :
                # le plus court chemin n'est plus défini de façon stable, donc on
                # ne reporte pas d'optimalité (évite une comparaison trompeuse).
                if (not dynamic) and r["success"] and bfs_optimal and r["path_len"] is not None:
                    r["optimality"] = r["path_len"] / bfs_optimal
                else:
                    r["optimality"] = None

                data[size][algo].append(r)
                done += 1
                if progress_cb:
                    progress_cb(done, total_steps)

    # Agrégation
    agg = {}
    for size in sizes:
        agg[size] = {}
        for algo in algos:
            agg[size][algo] = _aggregate(data[size][algo])

    return agg


# ══════════════════════════════════════════════════════════════
#  INTERFACE TKINTER
# ══════════════════════════════════════════════════════════════

class BenchmarkPanel(ttk.Frame):
    """Panneau complet de benchmark intégrable dans un onglet."""

    def __init__(self, parent, get_agent_fn, **kwargs):
        super().__init__(parent, **kwargs)
        self._get_agent = get_agent_fn   # callable → DQNAgent or None
        self._results   = None
        self._thread    = None
        self._fig       = None
        self._canvas_widget = None
        self._build_ui()

    # ── Construction de l'interface ───────────────────────────

    def _build_ui(self):
        # ── Panneau de contrôle (gauche) ──────────────────────
        ctrl = ttk.Frame(self, width=220)
        ctrl.pack(side="left", fill="y", padx=(8, 4), pady=8)
        ctrl.pack_propagate(False)

        ttk.Label(ctrl, text="BENCHMARK", font=("Segoe UI", 11, "bold"),
                  foreground="#58a6ff").pack(anchor="w", pady=(0, 8))

        # Métrique
        ttk.Label(ctrl, text="Métrique à comparer").pack(anchor="w")
        self._metric_var = tk.StringVar(value="Temps (ms)")
        self._metric_cb  = ttk.Combobox(ctrl, textvariable=self._metric_var,
                                        values=list(METRICS.keys()),
                                        state="readonly", width=22)
        self._metric_cb.pack(fill="x", pady=(0, 8))

        # Tailles
        ttk.Label(ctrl, text="Tailles de labyrinthe").pack(anchor="w")
        sizes_frame = ttk.Frame(ctrl)
        sizes_frame.pack(fill="x", pady=(0, 8))
        self._size_vars = {}
        default_sizes = {5: True, 11: True, 21: True, 31: True, 41: True, 51: False}
        for s, checked in default_sizes.items():
            var = tk.BooleanVar(value=checked)
            ttk.Checkbutton(sizes_frame, text=f"{s}×{s}", variable=var).pack(anchor="w")
            self._size_vars[s] = var

        # Nombre de runs
        ttk.Label(ctrl, text="Runs par taille").pack(anchor="w")
        self._runs_var = tk.StringVar(value="15")
        ttk.Combobox(ctrl, textvariable=self._runs_var,
                     values=["5", "10", "15", "20", "30", "50"],
                     state="readonly", width=8).pack(anchor="w", pady=(0, 8))

        # Mode dynamique + stratégie de mutation
        self._dynamic_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctrl, text="Labyrinthes dynamiques",
                        variable=self._dynamic_var).pack(anchor="w", pady=(0, 2))
        ttk.Label(ctrl, text="Stratégie mutation :").pack(anchor="w")
        self._mutation_var = tk.StringVar(value="Aléatoire")
        ttk.Combobox(ctrl, textvariable=self._mutation_var,
                     values=["Aléatoire", "Portes cycliques"],
                     state="readonly", width=18).pack(fill="x", pady=(0, 8))

        # Inclure DQN
        self._dqn_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Inclure l'agent DQN",
                        variable=self._dqn_var).pack(anchor="w", pady=(0, 4))

        ttk.Label(ctrl, text="(agent doit être entraîné)",
                  font=("Segoe UI", 7), foreground="#666").pack(anchor="w", pady=(0, 8))

        # Bouton
        self._run_btn = ttk.Button(ctrl, text="▶  Lancer le benchmark",
                                   command=self._start)
        self._run_btn.pack(fill="x", pady=(4, 0))

        # Barre de progression
        self._prog_var = tk.DoubleVar(value=0)
        self._prog_bar = ttk.Progressbar(ctrl, variable=self._prog_var,
                                          maximum=100, length=200)
        self._prog_bar.pack(fill="x", pady=(6, 0))
        self._prog_lbl = ttk.Label(ctrl, text="Prêt", foreground="#58a6ff",
                                    font=("Segoe UI", 8))
        self._prog_lbl.pack(anchor="w")

        ttk.Separator(ctrl, orient="horizontal").pack(fill="x", pady=10)

        # Export
        ttk.Label(ctrl, text="Exporter", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        ttk.Button(ctrl, text="💾 Sauvegarder le graphique",
                   command=self._save_figure).pack(fill="x", pady=(4, 0))

        # ── Zone graphique (droite) ───────────────────────────
        self._chart_frame = ttk.Frame(self)
        self._chart_frame.pack(side="left", fill="both", expand=True, padx=(4, 8), pady=8)

        if not MPL_OK:
            ttk.Label(self._chart_frame,
                      text="matplotlib non disponible.\nInstallez-le : pip install matplotlib",
                      foreground="#e94560").pack(expand=True)
        else:
            self._init_figure()

    # ── Figure matplotlib ─────────────────────────────────────

    def _init_figure(self):
        self._fig, self._ax = plt.subplots(figsize=(8, 5))
        self._fig.patch.set_facecolor("#0d1117")
        self._ax.set_facecolor("#161b22")
        for spine in self._ax.spines.values():
            spine.set_edgecolor("#30363d")
        self._ax.tick_params(colors="#c9d1d9")
        self._ax.xaxis.label.set_color("#c9d1d9")
        self._ax.yaxis.label.set_color("#c9d1d9")
        self._ax.title.set_color("#e6edf3")

        self._mpl_canvas = FigureCanvasTkAgg(self._fig, master=self._chart_frame)
        self._mpl_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._ax.text(0.5, 0.5, "Lancez un benchmark pour afficher les résultats",
                      transform=self._ax.transAxes, ha="center", va="center",
                      color="#555", fontsize=12)
        self._mpl_canvas.draw()

    # ── Lancement du benchmark ────────────────────────────────

    def _start(self):
        if self._thread and self._thread.is_alive():
            return

        sizes = [s for s, var in self._size_vars.items() if var.get()]
        if not sizes:
            return
        sizes.sort()

        try:
            n_runs = int(self._runs_var.get())
        except ValueError:
            n_runs = 15

        dynamic  = self._dynamic_var.get()
        agent    = self._get_agent() if self._dqn_var.get() else None
        if agent is not None and agent.best_success == 0.0 and agent.episodes < 50:
            if not messagebox.askyesno(
                    "Agent peu entraîné",
                    f"L'agent n'a que {agent.episodes} épisode(s) et un taux de succès de 0%.\n"
                    "Les résultats DQN/PPO seront ceux d'une politique quasi-aléatoire.\n\n"
                    "Continuer quand même ?"):
                return
        mutation = {"Aléatoire": "random",
                    "Portes cycliques": "door_cycle"}.get(
                        self._mutation_var.get(), "random")

        self._run_btn.config(state="disabled")
        self._prog_var.set(0)
        self._prog_lbl.config(text="Démarrage…")

        self._thread = threading.Thread(
            target=self._worker,
            args=(sizes, n_runs, dynamic, agent, mutation),
            daemon=True,
        )
        self._thread.start()

    def _worker(self, sizes, n_runs, dynamic, agent, mutation_strategy="random"):
        def cb(done, total):
            pct = done / total * 100
            self.after(0, self._prog_var.set, pct)
            self.after(0, self._prog_lbl.config,
                       {"text": f"{done}/{total} runs ({pct:.0f}%)"})

        try:
            results = run_benchmark(sizes, n_runs, dynamic, agent,
                                    progress_cb=cb,
                                    mutation_strategy=mutation_strategy)
            self._results = results
            self.after(0, self._draw_results)
        except Exception as exc:
            self.after(0, self._prog_lbl.config,
                       {"text": f"Erreur : {exc}", "foreground": "#e94560"})
        finally:
            self.after(0, self._run_btn.config, {"state": "normal"})
            self.after(0, self._prog_lbl.config, {"text": "Terminé ✓"})

    # ── Affichage des résultats ───────────────────────────────

    def _draw_results(self):
        if not MPL_OK or self._results is None:
            return

        metric_name = self._metric_var.get()
        metric_key  = METRICS[metric_name]

        sizes  = sorted(self._results.keys())
        algos  = list(next(iter(self._results.values())).keys())

        self._ax.clear()
        self._ax.set_facecolor("#161b22")

        has_data = False
        patches  = []
        for algo in algos:
            color  = ALGO_COLORS.get(algo, "#ffffff")
            means  = []
            stds   = []
            xs     = []
            for size in sizes:
                if algo not in self._results[size]:
                    continue
                m, s = self._results[size][algo][metric_key]
                if not np.isnan(m):
                    xs.append(size)
                    means.append(m)
                    stds.append(s)
                    has_data = True

            if xs:
                xs_arr    = np.array(xs)
                means_arr = np.array(means)
                stds_arr  = np.array(stds)

                self._ax.plot(xs_arr, means_arr,
                              color=color, linewidth=2.5,
                              marker="o", markersize=6, label=algo)
                self._ax.fill_between(xs_arr,
                                      means_arr - stds_arr,
                                      means_arr + stds_arr,
                                      color=color, alpha=0.15)
                patches.append(mpatches.Patch(color=color, label=algo))

        # Mise en forme
        label_y   = METRIC_LABELS.get(metric_key, metric_key)
        dyn_label = " (dynamique)" if self._dynamic_var.get() else ""
        self._ax.set_title(f"{label_y}{dyn_label}", color="#e6edf3", fontsize=12, pad=10)
        self._ax.set_xlabel("Taille du labyrinthe (N×N)", color="#c9d1d9")
        self._ax.set_ylabel(label_y, color="#c9d1d9")
        self._ax.set_xticks(sizes)
        self._ax.tick_params(colors="#c9d1d9")

        for spine in self._ax.spines.values():
            spine.set_edgecolor("#30363d")
        self._ax.grid(True, color="#21262d", linestyle="--", linewidth=0.8)

        if patches:
            self._ax.legend(handles=patches, facecolor="#161b22",
                            edgecolor="#30363d", labelcolor="#c9d1d9",
                            fontsize=10)

        if not has_data:
            self._ax.text(0.5, 0.5, "Aucune donnée disponible",
                          transform=self._ax.transAxes,
                          ha="center", va="center", color="#555", fontsize=12)

        self._fig.tight_layout()
        self._mpl_canvas.draw()

    # ── Export ────────────────────────────────────────────────

    def _save_figure(self):
        if not MPL_OK or self._fig is None:
            return
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
            title="Exporter le graphique",
        )
        if path:
            self._fig.savefig(path, bbox_inches="tight",
                              facecolor=self._fig.get_facecolor(), dpi=150)