"""
main.py — Interface graphique du Maze RL Explorer
==================================================
Ce fichier gère uniquement l'interface (Tkinter).
Toute la logique IA est dans agent.py.

Structure du projet :
  main.py    ← Lance l'application (ce fichier)
  agent.py   ← IA, entraînement, sauvegarde

Sauvegarde automatique dans : maze_agent.pt
(même dossier que ce fichier)
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import queue
import time
import os
from collections import deque
from heapq import heappush, heappop

import json
import numpy as np

# ── Import de toute la logique IA depuis agent.py ──────────
from agent import (
    DQNAgent, PPOAgent, MazeEnv, train_agent,
    SAVE_PATH, META_PATH
)
from core import generate_maze, get_neighbors, bfs, dfs, astar
from benchmark import BenchmarkPanel

_MUTATION_LABELS = {
    "Aléatoire":       "random",
    "Portes cycliques": "door_cycle",
}


# ══════════════════════════════════════════════════════════════
#  COULEURS & CONSTANTES
# ══════════════════════════════════════════════════════════════

CELL           = 12
WALL_COLOR     = "#1a1a2e"
PATH_COLOR     = "#e8e8f0"
AGENT_COLOR    = "#e94560"
GOAL_COLOR     = "#0f9b58"
START_COLOR    = "#f5a623"
SOLUTION_COLOR = "#7b2fff"
BFS_COLOR      = "#00b4d8"
DFS_COLOR      = "#f77f00"
ASTAR_COLOR    = "#ffC0CB"



# ══════════════════════════════════════════════════════════════
#  CANVAS LABYRINTHE
# ══════════════════════════════════════════════════════════════

class MazeCanvas(tk.Canvas):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=WALL_COLOR, **kwargs)
        self.grid_data = None
        self.start = self.goal = None
        self._cell = CELL

    def set_maze(self, grid, start, goal, cell_size=None):
        self.grid_data = grid
        self.start, self.goal = start, goal
        if cell_size: self._cell = cell_size
        H, W = len(grid), len(grid[0])
        self.config(width=W*self._cell, height=H*self._cell)
        self.draw_base()

    def _rect(self, r, c, color, tag="cell"):
        x0, y0 = c*self._cell, r*self._cell
        self.create_rectangle(x0, y0, x0+self._cell, y0+self._cell,
                               fill=color, outline="", tags=tag)

    def draw_base(self):
        self.delete("all")
        if not self.grid_data: return
        for r, row in enumerate(self.grid_data):
            for c, val in enumerate(row):
                self._rect(r, c, PATH_COLOR if val == 1 else WALL_COLOR)
        self._rect(*self.start, START_COLOR)
        self._rect(*self.goal,  GOAL_COLOR)

    def color_cells(self, cells, color, tag="overlay"):
        for r, c in cells:
            x0, y0 = c*self._cell, r*self._cell
            self.create_rectangle(x0, y0, x0+self._cell, y0+self._cell,
                                   fill=color, outline="", tags=tag)

    def draw_agent(self, pos):
        self.delete("agent")
        r, c = pos
        pad = max(1, self._cell // 4)
        self.create_oval(c*self._cell+pad, r*self._cell+pad,
                          (c+1)*self._cell-pad, (r+1)*self._cell-pad,
                          fill=AGENT_COLOR, outline="white", width=1, tags="agent")


# ══════════════════════════════════════════════════════════════
#  GRAPHIQUES
# ══════════════════════════════════════════════════════════════

class RewardChart(tk.Canvas):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg="#0d1117", **kwargs)
        self._rewards = []
        self._success = []
        self.bind("<Configure>", lambda e: self._redraw())

    def update_data(self, rewards, success_history=None):
        self._rewards = rewards
        self._success = success_history or []
        self._redraw()

    def _redraw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10 or h < 10 or len(self._rewards) < 2: return
        pad = 30
        cw, ch = w - 2*pad, h - 2*pad
        self.create_line(pad, pad, pad, h-pad, fill="#444")
        self.create_line(pad, h-pad, w-pad, h-pad, fill="#444")
        self.create_text(w-pad, h-pad+10, text=f"ep {len(self._rewards)}",
                         fill="#555", font=("mono", 7), anchor="e")
        mn, mx = min(self._rewards), max(self._rewards)
        rng = mx - mn or 1
        def xy(i, v):
            return (pad + i/(len(self._rewards)-1)*cw,
                    h - pad - (v-mn)/rng*ch)
        pts = [xy(i, v) for i, v in enumerate(self._rewards)]
        for i in range(len(pts)-1):
            self.create_line(*pts[i], *pts[i+1], fill="#1e4a7a")
        win = max(5, len(self._rewards)//10)
        if len(self._rewards) >= win:
            ma = np.convolve(self._rewards, np.ones(win)/win, mode='valid')
            mp = [xy(i+win-1, v) for i, v in enumerate(ma)]
            for i in range(len(mp)-1):
                self.create_line(*mp[i], *mp[i+1], fill="#e94560", width=2)
        if self._success:
            sp = [(pad + ep/len(self._rewards)*cw, h-pad-r*ch)
                  for ep, r in self._success]
            for i in range(len(sp)-1):
                self.create_line(*sp[i], *sp[i+1], fill="#0f9b58", width=2, dash=(4,2))


class ComparisonChart(tk.Canvas):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg="#0d1117", **kwargs)
        self._data = None; self._mode = None
        self.bind("<Configure>", lambda e: self._redraw())

    def draw_classic(self, r):   self._data=r; self._mode="classic";  self._redraw()
    def draw_comparison(self, r):self._data=r; self._mode="compare";  self._redraw()

    def _redraw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 20 or h < 20 or not self._data: return
        if self._mode == "classic":
            algos = list(self._data.keys())
            # "Chemin" est toujours identique dans un labyrinthe parfait (1 seul chemin)
            # → on montre uniquement les métriques qui diffèrent vraiment
            metrics = [
                ("Exploré",  [self._data[a]["explored"]  for a in algos], None),
                ("Tps (ms)", [self._data[a]["time_ms"]   for a in algos], None),
            ]
            colors = {"BFS": "#00b4d8", "DFS": "#f77f00", "A*": "#7b2fff"}
            self._bars(w, h, algos, metrics, colors)
        else:
            algos = list(self._data.keys())
            colors = {"BFS":"#00b4d8","DFS":"#f77f00","A*":"#7b2fff","DQN":"#e94560"}
            metrics = [
                ("Succès %",  [self._data[a]["rate"]*100      for a in algos], None),
                ("Exploré",   [self._data[a]["avg_explored"]  for a in algos], None),
                ("Tps (ms)",  [self._data[a]["avg_time"]      for a in algos], None),
            ]
            self._bars(w, h, algos, metrics, colors)

    def _bars(self, w, h, algos, metrics, colors):
        pl, pr, pt, pb = 30, 10, 20, 40
        cw, ch = w-pl-pr, h-pt-pb
        ng, nb = len(metrics), len(algos)
        gg, bg = 12, 2
        gw = (cw - gg*(ng-1)) / ng
        bw = (gw - bg*(nb-1)) / nb
        ac = ["#00b4d8","#f77f00","#7b2fff","#e94560"]
        self.create_line(pl, pt, pl, h-pb, fill="#333")
        self.create_line(pl, h-pb, w-pr, h-pb, fill="#333")
        for gi, (lbl, vals, _) in enumerate(metrics):
            mx = max(vals) if any(v>0 for v in vals) else 1
            gx = pl + gi*(gw+gg)
            self.create_text(gx+gw/2, h-pb+12, text=lbl,
                             fill="#aaa", font=("Segoe UI",7), anchor="n")
            for bi, (algo, val) in enumerate(zip(algos, vals)):
                bx = gx + bi*(bw+bg)
                bh = (val/mx)*ch if mx else 0
                by = h-pb-bh
                col = colors.get(algo, ac[bi%len(ac)])
                self.create_rectangle(bx, by, bx+bw, h-pb, fill=col, outline="")
                if bh > 10:
                    self.create_text(bx+bw/2, by-3,
                        text=f"{val:.0f}" if val>=1 else f"{val:.2f}",
                        fill="#ddd", font=("Segoe UI",6), anchor="s")
        lx = pl
        for i, algo in enumerate(algos):
            col = colors.get(algo, ac[i%len(ac)])
            self.create_rectangle(lx, pt-12, lx+10, pt-4, fill=col, outline="")
            self.create_text(lx+13, pt-8, text=algo,
                             fill="#aaa", font=("Segoe UI",7), anchor="w")
            lx += 10 + len(algo)*6 + 8


# ══════════════════════════════════════════════════════════════
#  APPLICATION PRINCIPALE
# ══════════════════════════════════════════════════════════════

class App(tk.Tk):

    SIZES = {
        "Petit (11×11)":      11,
        "Moyen (21×21)":      21,
        "Grand (31×31)":      31,
        "Très grand (41×41)": 41,
    }

    def __init__(self):
        super().__init__()
        self.title("Maze RL Explorer")
        self.configure(bg="#0d1117")
        self.resizable(True, True)

        self.grid_data = None
        self.start = self.goal = None
        self.agent: DQNAgent = None
        self.stop_event     = threading.Event()
        self.progress_queue = queue.Queue()
        self._rewards_history = []
        self._success_history = []
        self._anim_after = None
        self._speed_ms   = 30
        self._cell_size  = 12

        self._build_ui()
        self._poll_queue()
        self._check_existing_model()

    # ── VÉRIF MODÈLE AU DÉMARRAGE ────────────────────────

    def _check_existing_model(self):
        if not DQNAgent.model_exists():
            return
        info = DQNAgent.model_info()
        detail = ""
        if info:
            detail = (f"\n\nÉpisodes : {info.get('episodes','?')}"
                      f"\nMeilleur taux : {info.get('best_success',0)*100:.0f}%"
                      f"\nSauvegardé le : {info.get('saved_at','?')}")
        if messagebox.askyesno("Modèle détecté",
                f"Un agent entraîné existe :\n{SAVE_PATH}{detail}"
                "\n\nVoulez-vous le charger ?"):
            self._load_agent()

    # ── BUILD UI ─────────────────────────────────────────

    def _build_ui(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background="#0d1117", foreground="#e8e8f0",
                    fieldbackground="#161b22", font=("Segoe UI", 9))
        s.configure("TButton", background="#21262d", foreground="#e8e8f0",
                    relief="flat", padding=6)
        s.map("TButton", background=[("active","#30363d")])
        s.configure("Accent.TButton", background="#e94560", foreground="white")
        s.map("Accent.TButton", background=[("active","#c73652")])
        s.configure("Green.TButton", background="#0f9b58", foreground="white")
        s.map("Green.TButton", background=[("active","#0a7a45")])
        for w in ["TLabel","TFrame","TLabelframe"]:
            s.configure(w, background="#0d1117", foreground="#e8e8f0")
        s.configure("TLabelframe", relief="flat", borderwidth=1)
        s.configure("TLabelframe.Label", foreground="#58a6ff",
                    font=("Segoe UI",9,"bold"), background="#0d1117")
        s.configure("TCombobox", fieldbackground="#161b22", foreground="#e8e8f0")
        s.configure("TProgressbar", troughcolor="#161b22", background="#e94560")
        s.configure("TScale", background="#0d1117", troughcolor="#161b22")
        s.configure("Treeview", background="#161b22", foreground="#e8e8f0",
                    fieldbackground="#161b22", rowheight=22)
        s.configure("Treeview.Heading", background="#21262d", foreground="#58a6ff",
                    font=("Segoe UI",8,"bold"))
        s.map("Treeview", background=[("selected","#21262d")])

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_center()
        self._build_right_panel()

    def _build_sidebar(self):
        sb = ttk.Frame(self, padding=10)
        sb.grid(row=0, column=0, sticky="ns", padx=(5,0), pady=5)

        # Labyrinthe
        lf = ttk.LabelFrame(sb, text="⬛ Labyrinthe", padding=8)
        lf.pack(fill="x", pady=(0,8))
        ttk.Label(lf, text="Taille :").pack(anchor="w")
        self.size_var = tk.StringVar(value="Moyen (21×21)")
        ttk.Combobox(lf, textvariable=self.size_var, values=list(self.SIZES.keys()),
                     width=18).pack(fill="x", pady=(2,6))
        ttk.Button(lf, text="Générer", command=self._generate,
                   style="Accent.TButton").pack(fill="x")
        self.dynamic_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(lf, text="Dynamique (murs bougent)",
                        variable=self.dynamic_var).pack(anchor="w", pady=(4,2))
        ttk.Label(lf, text="Stratégie mutation :").pack(anchor="w")
        self.mutation_var = tk.StringVar(value="Aléatoire")
        ttk.Combobox(lf, textvariable=self.mutation_var,
                     values=list(_MUTATION_LABELS.keys()),
                     state="readonly", width=18).pack(fill="x", pady=(0,2))

        # Algos classiques
        lf2 = ttk.LabelFrame(sb, text="🔍 Algorithmes Classiques", padding=8)
        lf2.pack(fill="x", pady=(0,8))
        for algo in ["BFS","DFS","A*"]:
            ttk.Button(lf2, text=algo, command=lambda a=algo: self._run_classic(a)
                       ).pack(fill="x", pady=1)

        # Agent RL
        lf3 = ttk.LabelFrame(sb, text="🧠 Agent RL", padding=8)
        lf3.pack(fill="x", pady=(0,8))
        ttk.Label(lf3, text="Algorithme :").pack(anchor="w")
        self.algo_var = tk.StringVar(value="DQN")
        ttk.Combobox(lf3, textvariable=self.algo_var,
                     values=["DQN", "PPO"],
                     state="readonly", width=18).pack(fill="x", pady=(2,6))
        ttk.Label(lf3, text="Épisodes :").pack(anchor="w")
        self.ep_var = tk.StringVar(value="500")
        ttk.Combobox(lf3, textvariable=self.ep_var,
                     values=["100","300","500","1000","2000","5000"],
                     width=18).pack(fill="x", pady=(2,6))
        self.continue_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(lf3, text="Continuer si agent chargé",
                        variable=self.continue_var).pack(anchor="w", pady=(0,4))
        self.train_btn = ttk.Button(lf3, text="▶ Entraîner",
                                    command=self._start_training, style="Accent.TButton")
        self.train_btn.pack(fill="x")
        self.stop_btn = ttk.Button(lf3, text="⏹ Arrêter",
                                   command=self._stop_training, state="disabled")
        self.stop_btn.pack(fill="x", pady=(2,0))
        self.progress_bar = ttk.Progressbar(lf3, mode="determinate", maximum=100)
        self.progress_bar.pack(fill="x", pady=(6,0))
        self.progress_lbl = ttk.Label(lf3, text="Prêt", foreground="#58a6ff",
                                      font=("Segoe UI",8))
        self.progress_lbl.pack(anchor="w")
        self.test_btn = ttk.Button(lf3, text="🎮 Tester l'agent",
                                   command=self._test_agent, state="disabled")
        self.test_btn.pack(fill="x", pady=(6,0))

        # Sauvegarde
        lf4 = ttk.LabelFrame(sb, text="💾 Modèle", padding=8)
        lf4.pack(fill="x", pady=(0,8))
        self.save_btn = ttk.Button(lf4, text="💾 Sauvegarder maintenant",
                                   command=self._save_agent, state="disabled",
                                   style="Green.TButton")
        self.save_btn.pack(fill="x", pady=(0,2))
        ttk.Button(lf4, text="📂 Charger un autre fichier .pt",
                   command=self._load_agent_dialog).pack(fill="x")
        self.model_lbl = ttk.Label(lf4, text="Aucun modèle chargé",
                                   foreground="#555", font=("Segoe UI",7), wraplength=180)
        self.model_lbl.pack(anchor="w", pady=(4,0))

        # Benchmark
        ttk.Button(sb, text="📊 Benchmark avancé",
                   command=self._open_benchmark,
                   style="Green.TButton").pack(fill="x", pady=(0, 8))

        # Vitesse
        lf5 = ttk.LabelFrame(sb, text="⚡ Vitesse animation", padding=8)
        lf5.pack(fill="x", pady=(0,8))
        self.speed_var = tk.IntVar(value=30)
        ttk.Scale(lf5, from_=1, to=200, variable=self.speed_var,
                  command=self._update_speed).pack(fill="x")
        self.speed_lbl = ttk.Label(lf5, text="Délai : 30ms", foreground="#888")
        self.speed_lbl.pack(anchor="w")

        self.status_lbl = ttk.Label(sb, text="Générez un labyrinthe pour commencer.",
                                    foreground="#888", wraplength=185, font=("Segoe UI",8))
        self.status_lbl.pack(anchor="w", pady=(6,0))

    def _build_center(self):
        center = ttk.Frame(self, padding=5)
        center.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        center.rowconfigure(0, weight=1)
        center.columnconfigure(0, weight=1)

        cf = ttk.LabelFrame(center, text="🗺  Labyrinthe", padding=5)
        cf.grid(row=0, column=0, sticky="nsew")
        cf.rowconfigure(0, weight=1); cf.columnconfigure(0, weight=1)

        vs = ttk.Scrollbar(cf, orient="vertical")
        hs = ttk.Scrollbar(cf, orient="horizontal")
        vs.grid(row=0, column=1, sticky="ns")
        hs.grid(row=1, column=0, sticky="ew")
        self.maze_canvas = MazeCanvas(cf, yscrollcommand=vs.set, xscrollcommand=hs.set)
        self.maze_canvas.grid(row=0, column=0, sticky="nsew")
        vs.config(command=self.maze_canvas.yview)
        hs.config(command=self.maze_canvas.xview)
        self.maze_canvas.config(scrollregion=(0,0,400,400))

        lf = ttk.Frame(center)
        lf.grid(row=1, column=0, sticky="ew", pady=(4,0))
        for label, color in [("Départ",START_COLOR),("Sortie",GOAL_COLOR),
                              ("Agent",AGENT_COLOR),("BFS",BFS_COLOR),
                              ("DFS",DFS_COLOR),("A*",ASTAR_COLOR)]:
            tk.Label(lf, bg=color, width=2).pack(side="left", padx=(8,2))
            ttk.Label(lf, text=label, foreground="#aaa",
                      font=("Segoe UI",8)).pack(side="left", padx=(0,6))

    def _build_right_panel(self):
        rp = ttk.Frame(self, padding=10)
        rp.grid(row=0, column=2, sticky="ns", padx=(0,5), pady=5)

        sf = ttk.LabelFrame(rp, text="📊 Stats", padding=8)
        sf.pack(fill="x", pady=(0,8))
        self.stat_vars = {}
        for i, lbl in enumerate(["Épisode","Reward","Succès","Best succès"]):
            ttk.Label(sf, text=lbl+":", foreground="#888",
                      font=("Segoe UI",8)).grid(row=i, column=0, sticky="w", pady=1)
            var = tk.StringVar(value="—")
            ttk.Label(sf, textvariable=var, foreground="#58a6ff",
                      font=("Segoe UI",8,"bold")).grid(row=i, column=1, sticky="e",
                      padx=(10,0), pady=1)
            self.stat_vars[lbl] = var

        cf = ttk.LabelFrame(rp, text="📈 Courbe d'apprentissage", padding=5)
        cf.pack(fill="both", expand=True, pady=(0,8))
        self.reward_chart = RewardChart(cf, width=260, height=200)
        self.reward_chart.pack(fill="both", expand=True)


    # ── GÉNÉRATION ───────────────────────────────────────

    def _parse_size(self):
        """Lit la taille depuis le combobox (preset ou valeur libre)."""
        txt = self.size_var.get().strip()
        if txt in self.SIZES:
            return self.SIZES[txt]
        # Accepte une saisie libre : nombre impair ≥ 5
        try:
            n = int(txt)
            if n < 5:
                n = 5
            return n | 1   # force impair
        except ValueError:
            return None

    def _generate(self):
        size = self._parse_size()
        if size is None:
            messagebox.showerror("Erreur", "Taille invalide (entrez un nombre ≥ 5).")
            return
        self._set_status("Génération...")
        self.after(10, lambda: self._do_generate(size))

    def _do_generate(self, size):
        self.grid_data, self.start, self.goal = generate_maze(size, size)
        cs = max(3, min(20, 240 // size))   # taille de cellule adaptative
        self._cell_size = cs
        self.maze_canvas.set_maze(self.grid_data, self.start, self.goal, cs)
        self.maze_canvas.config(scrollregion=(0,0,
            len(self.grid_data[0])*cs, len(self.grid_data)*cs))
        self._set_status(f"Labyrinthe {size}×{size} généré.")
        if self.agent: self.test_btn.config(state="normal")

    # ── ALGOS CLASSIQUES ────────────────────────────────

    def _run_classic(self, algo):
        if not self.grid_data:
            messagebox.showwarning("Attention", "Générez d'abord un labyrinthe.")
            return
        self._cancel_anim()
        self.maze_canvas.draw_base()

        if self.dynamic_var.get():
            self._run_classic_dynamic(algo)
            return

        fn    = {"BFS":bfs,"DFS":dfs,"A*":astar}[algo]
        color = {"BFS":BFS_COLOR,"DFS":DFS_COLOR,"A*":ASTAR_COLOR}[algo]
        self._set_status(f"Résolution {algo}...")

        def task():
            t0 = time.perf_counter()
            path, visited = fn(self.grid_data, self.start, self.goal)
            elapsed = time.perf_counter() - t0
            self.after(0, lambda: self._animate_exploration(visited, color, path,
                callback=lambda: self._set_status(
                    f"{algo} ✓  |  {len(path)-1 if path else '?'} pas"
                    f"  |  {len(visited)} nœuds explorés  |  {elapsed*1000:.1f} ms"
                )))
        threading.Thread(target=task, daemon=True).start()

    # ── Résolution pas-à-pas (mode dynamique) ──────────────

    @staticmethod
    def _make_stepper(algo, grid, start, goal):
        """Crée un itérateur pas-à-pas pour BFS / DFS / A*."""
        came_from = {start: None}
        visited   = []

        if algo == "BFS":
            frontier = deque([start])
            def step():
                while frontier:
                    node = frontier.popleft()
                    if grid[node[0]][node[1]] != 1 and node != start:
                        continue
                    visited.append(node)
                    if node != goal:
                        for nb in get_neighbors(grid, *node):
                            if nb not in came_from:
                                came_from[nb] = node
                                frontier.append(nb)
                    return node, visited, came_from
                return None, visited, came_from
            return step

        if algo == "DFS":
            frontier = [start]
            seen     = {start}
            def step():
                while frontier:
                    node = frontier.pop()
                    if grid[node[0]][node[1]] != 1 and node != start:
                        continue
                    visited.append(node)
                    if node != goal:
                        for nb in sorted(get_neighbors(grid, *node)):
                            if nb not in seen:
                                seen.add(nb)
                                came_from[nb] = node
                                frontier.append(nb)
                    return node, visited, came_from
                return None, visited, came_from
            return step

        # A*
        h       = lambda a: abs(a[0] - goal[0]) + abs(a[1] - goal[1])
        counter = [0]
        frontier = [(h(start), 0, 0, start)]
        g_cost  = {start: 0}
        closed  = set()
        def step():
            while frontier:
                _, cost, _, node = heappop(frontier)
                if node in closed:
                    continue
                if grid[node[0]][node[1]] != 1 and node != start:
                    continue
                closed.add(node)
                visited.append(node)
                if node != goal:
                    for nb in get_neighbors(grid, *node):
                        ng = cost + 1
                        if nb not in g_cost or ng < g_cost[nb]:
                            g_cost[nb] = ng
                            came_from[nb] = node
                            counter[0] += 1
                            heappush(frontier, (ng + h(nb), ng, counter[0], nb))
                return node, visited, came_from
            return None, visited, came_from
        return step

    def _run_classic_dynamic(self, algo):
        """Résolution pas-à-pas avec mutations du labyrinthe."""
        import copy
        grid  = copy.deepcopy(self.grid_data)
        mutation = _MUTATION_LABELS.get(self.mutation_var.get(), "random")
        env   = MazeEnv(grid, self.start, self.goal, dynamic=True,
                        mutation_strategy=mutation)
        color = {"BFS": BFS_COLOR, "DFS": DFS_COLOR, "A*": ASTAR_COLOR}[algo]

        stepper     = self._make_stepper(algo, grid, self.start, self.goal)
        mut_counter = [0]

        def tick():
            node, visited, came_from = stepper()

            if node is None:
                self._set_status(
                    f"{algo} ✗ Pas de chemin  |  {len(visited)} explorés (dynamique)")
                return

            # Colorier la cellule explorée
            if node != self.start and node != self.goal:
                self.maze_canvas.color_cells([node], color, tag="explore")

            # Mutation périodique
            mut_counter[0] += 1
            if mut_counter[0] >= MazeEnv.MUTATE_INTERVAL:
                mut_counter[0] = 0
                changes = env._mutate()
                for r, c, val in changes:
                    self.maze_canvas._rect(r, c,
                        PATH_COLOR if val == 1 else WALL_COLOR, tag="cell")
                if changes:
                    self.maze_canvas._rect(*self.start, START_COLOR, tag="cell")
                    self.maze_canvas._rect(*self.goal,  GOAL_COLOR,  tag="cell")

            if node == self.goal:
                path, cur = [], self.goal
                while cur is not None:
                    path.append(cur)
                    cur = came_from.get(cur)
                path.reverse()
                self.maze_canvas.color_cells(
                    [n for n in path if n not in (self.start, self.goal)],
                    SOLUTION_COLOR, tag="path")
                self.maze_canvas.color_cells([self.goal], GOAL_COLOR, tag="path")
                self._set_status(
                    f"{algo} ✓  |  {len(path)-1} pas  |  "
                    f"{len(visited)} explorés (dynamique)")
            else:
                self._anim_after = self.after(self._speed_ms, tick)

        self._set_status(f"Résolution {algo} (dynamique)...")
        self._anim_after = self.after(self._speed_ms, tick)

    def _animate_exploration(self, visited, color, path, callback=None):
        self._cancel_anim()
        cells = [n for n in visited if n != self.start and n != self.goal]
        step = [0]
        def tick():
            batch = max(1, len(cells)//200)
            end = min(step[0]+batch, len(cells))
            self.maze_canvas.color_cells(cells[step[0]:end], color, tag="explore")
            step[0] = end
            if step[0] < len(cells):
                self._anim_after = self.after(self._speed_ms, tick)
            else:
                if path:
                    self.maze_canvas.color_cells(
                        [n for n in path if n not in (self.start, self.goal)],
                        SOLUTION_COLOR, tag="path")
                    self.maze_canvas.color_cells([self.goal], GOAL_COLOR, tag="path")
                if callback: callback()
        self._anim_after = self.after(0, tick)

    def _open_benchmark(self):
        win = tk.Toplevel(self)
        win.title("Benchmark avancé — Maze RL Explorer")
        win.configure(bg="#0d1117")
        win.geometry("1000x600")
        panel = BenchmarkPanel(win, get_agent_fn=lambda: self.agent)
        panel.pack(fill="both", expand=True)

    # ── ENTRAÎNEMENT ─────────────────────────────────────

    def _start_training(self):
        try:
            episodes = int(self.ep_var.get())
            assert episodes > 0
        except Exception:
            messagebox.showerror("Erreur", "Nombre d'épisodes invalide."); return

        size = self._parse_size()
        if size is None:
            messagebox.showerror("Erreur", "Taille invalide."); return
        algo     = self.algo_var.get().lower()   # 'dqn' ou 'ppo'
        mutation = _MUTATION_LABELS.get(self.mutation_var.get(), "random")
        existing = self.agent if (self.continue_var.get() and self.agent) else None
        # Ne pas réutiliser un agent d'un algo différent
        if existing is not None:
            expected = "ppo" if isinstance(existing, PPOAgent) else "dqn"
            if expected != algo:
                existing = None
        self.stop_event.clear()
        self._rewards_history.clear(); self._success_history.clear()
        self.train_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.test_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.progress_bar["value"] = 0
        self._set_status(f"Entraînement {algo.upper()} en cours...")

        def worker():
            try:
                agent, rh, sh = train_agent(
                    episodes, max(5, size),
                    self.progress_queue, self.stop_event,
                    existing_agent=existing,
                    checkpoint_path=SAVE_PATH,
                    generate_maze_fn=generate_maze,
                    dynamic=self.dynamic_var.get(),
                    algo=algo,
                    mutation_strategy=mutation,
                )
                self.progress_queue.put({"done":True, "agent":agent, "rh":rh, "sh":sh})
            except Exception as e:
                import traceback; traceback.print_exc()
                self.progress_queue.put({"error": str(e)})

        threading.Thread(target=worker, daemon=True).start()

    def _stop_training(self):
        self.stop_event.set()
        self.stop_btn.config(state="disabled")
        self._set_status("Arrêt en cours...")
        # Sauvegarde immédiate pour ne pas perdre les progrès
        if self.agent:
            try:
                self.agent.save()
                self._set_status("Arrêté — progression sauvegardée.")
            except Exception:
                pass

    def _poll_queue(self):
        try:
            while True:
                msg = self.progress_queue.get_nowait()
                if "error" in msg:
                    self._set_status(f"Erreur : {msg['error']}", error=True)
                    self._training_done(None); break
                if "done" in msg:
                    self.agent = msg["agent"]
                    self._rewards_history = msg["rh"]
                    self._success_history = msg["sh"]
                    self.reward_chart.update_data(self._rewards_history, self._success_history)
                    self._training_done(self.agent)
                    algo_lbl = "PPO" if isinstance(self.agent, PPOAgent) else "DQN"
                    fname    = os.path.basename(
                        PPOAgent.SAVE_PATH if isinstance(self.agent, PPOAgent) else SAVE_PATH)
                    self._set_status(
                        f"✓ {algo_lbl} terminé ! {len(self._rewards_history)} épisodes"
                        f" | Best : {self.agent.best_success*100:.0f}%"
                        f" | Sauvegardé dans {fname}")
                    self._update_model_lbl(); break
                ep, total = msg["ep"], msg["total"]
                self.progress_bar["value"] = ep/total*100
                eps = msg.get("ep_per_sec", 0)
                eta = (total-ep)/eps if eps > 0 else 0
                eta_s = f"{eta/60:.1f}min" if eta >= 60 else f"{eta:.0f}s"
                self.progress_lbl.config(
                    text=f"Ep {ep}/{total}  maze={msg.get('curr_size','?')}×"
                         f"{msg.get('curr_size','?')}  {eps:.1f}ep/s  ETA:{eta_s}")
                self.stat_vars["Épisode"].set(f"{ep}/{total}")
                self.stat_vars["Reward"].set(f"{msg['reward']:.1f}")
                if msg["success_rate"] is not None:
                    self.stat_vars["Succès"].set(f"{msg['success_rate']*100:.0f}%")
                self.stat_vars["Best succès"].set(f"{msg.get('best_success',0)*100:.0f}%")
                self.reward_chart.update_data(msg["rewards_history"], msg["success_history"])
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _training_done(self, agent):
        self.train_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        if agent:
            self.test_btn.config(state="normal")
            self.save_btn.config(state="normal")
        self.progress_bar["value"] = 100

    # ── SAUVEGARDE / CHARGEMENT ──────────────────────────

    def _save_agent(self):
        if not self.agent:
            messagebox.showwarning("Attention", "Aucun agent à sauvegarder."); return
        try:
            self.agent.save()
            fname = os.path.basename(
                PPOAgent.SAVE_PATH if isinstance(self.agent, PPOAgent) else SAVE_PATH)
            self._set_status(f"✓ Sauvegardé dans {fname}")
            self._update_model_lbl()
        except Exception as e:
            messagebox.showerror("Erreur", str(e))

    def _load_agent_dialog(self):
        path = filedialog.askopenfilename(
            filetypes=[("PyTorch model","*.pt"),("All files","*.*")],
            title="Charger un agent .pt")
        if path: self._load_agent(path)

    def _load_agent(self, path=None):
        try:
            grid, start, goal = generate_maze(5, 5)
            env = MazeEnv(grid, start, goal)

            # Détecter le type d'algorithme depuis les métadonnées
            algo_type = "dqn"
            meta_path = (path or SAVE_PATH).replace(".pt", "_meta.json")
            if path is None and not os.path.exists(meta_path):
                # Essayer aussi le meta PPO par défaut
                ppo_meta = PPOAgent.SAVE_PATH.replace(".pt", "_meta.json")
                if os.path.exists(ppo_meta):
                    with open(ppo_meta) as f:
                        algo_type = json.load(f).get("algo_type", "dqn")
                    path = PPOAgent.SAVE_PATH
            elif os.path.exists(meta_path):
                with open(meta_path) as f:
                    algo_type = json.load(f).get("algo_type", "dqn")

            if algo_type == "ppo":
                agent = PPOAgent(state_size=env.state_size)
                ok    = agent.load(path or PPOAgent.SAVE_PATH)
            else:
                agent = DQNAgent(state_size=env.state_size)
                ok    = agent.load(path)

            if not ok:
                self._set_status("Aucun modèle compatible trouvé.", error=True)
                return
            self.agent = agent
            self.test_btn.config(state="normal")
            self.save_btn.config(state="normal")
            self._set_status(f"✓ Agent {algo_type.upper()} chargé "
                             f"(ep={agent.episodes}, best={agent.best_success*100:.0f}%)")
            self._update_model_lbl()
        except Exception as e:
            messagebox.showerror("Erreur de chargement", str(e))

    def _update_model_lbl(self):
        if self.agent:
            algo = "PPO" if isinstance(self.agent, PPOAgent) else "DQN"
            self.model_lbl.config(
                text=f"{algo} | Ep: {self.agent.episodes} | "
                     f"Best: {self.agent.best_success*100:.0f}%",
                foreground="#0f9b58")
            return
        # Pas d'agent en mémoire — lire le meta sur disque
        info = DQNAgent.model_info() or PPOAgent.model_info()
        if info:
            algo = info.get("algo_type", "dqn").upper()
            self.model_lbl.config(
                text=f"{algo} | Ep: {info.get('episodes','?')} | "
                     f"Best: {info.get('best_success',0)*100:.0f}% | "
                     f"{info.get('saved_at','')}",
                foreground="#0f9b58")

    # ── TEST AGENT ───────────────────────────────────────

    def _test_agent(self):
        if not self.agent:
            messagebox.showwarning("Attention", "Aucun agent entraîné."); return
        if not self.grid_data:
            self._generate(); self.after(200, self._test_agent); return
        self._cancel_anim(); self.maze_canvas.draw_base()
        self._set_status("Test en cours...")

        dynamic = self.dynamic_var.get()
        if dynamic:
            import copy
            grid_copy = copy.deepcopy(self.grid_data)
            mutation  = _MUTATION_LABELS.get(self.mutation_var.get(), "random")
            env = MazeEnv(grid_copy, self.start, self.goal, dynamic=True,
                          mutation_strategy=mutation)
        else:
            env = MazeEnv(self.grid_data, self.start, self.goal)

        state = env.reset()

        if dynamic:
            self._test_live(env, state)
        else:
            positions = [env.pos]
            success = False
            for _ in range(env.MAX_STEPS):
                action = self.agent.act(state, greedy=True)
                state, _, done = env.step(action)
                positions.append(env.pos)
                if done:
                    success = (env.pos == env.goal); break
            self._animate_agent(positions, success, len(positions)-1)

    def _animate_agent(self, positions, success, n_steps):
        step = [0]
        def tick():
            if step[0] < len(positions):
                pos = positions[step[0]]
                if step[0] > 0:
                    self.maze_canvas.color_cells([positions[step[0]-1]], "#1a3a5c", tag="trail")
                self.maze_canvas.draw_agent(pos)
                step[0] += 1
                self._anim_after = self.after(self._speed_ms, tick)
            else:
                self._set_status(f"{'✓ Succès' if success else '✗ Échec'}  |  {n_steps} pas")
        self._anim_after = self.after(0, tick)

    def _test_live(self, env, state):
        """Animation pas-à-pas pour le mode dynamique — les murs bougent en direct."""
        ctx = {"state": state, "steps": 0, "prev": env.pos}
        self.maze_canvas.draw_agent(env.pos)

        def tick():
            if ctx["steps"] >= env.MAX_STEPS:
                self._set_status(f"✗ Timeout  |  {ctx['steps']} pas (dynamique)")
                return

            action = self.agent.act(ctx["state"], greedy=True)
            next_state, _, done = env.step(action)
            ctx["state"] = next_state
            ctx["steps"] += 1

            # Afficher les mutations sur le canvas
            if env._last_mutations:
                for r, c, val in env._last_mutations:
                    self.maze_canvas._rect(r, c,
                        PATH_COLOR if val == 1 else WALL_COLOR, tag="cell")
                # Redessiner départ/arrivée par-dessus
                self.maze_canvas._rect(*self.start, START_COLOR, tag="cell")
                self.maze_canvas._rect(*self.goal,  GOAL_COLOR,  tag="cell")

            # Traînée + agent
            self.maze_canvas.color_cells([ctx["prev"]], "#1a3a5c", tag="trail")
            ctx["prev"] = env.pos
            self.maze_canvas.draw_agent(env.pos)

            if done:
                success = (env.pos == env.goal)
                self._set_status(
                    f"{'✓ Succès' if success else '✗ Échec'}  |  "
                    f"{ctx['steps']} pas (dynamique)")
            else:
                self._anim_after = self.after(self._speed_ms, tick)

        self._anim_after = self.after(self._speed_ms, tick)

    # ── UTILITAIRES ──────────────────────────────────────

    def _cancel_anim(self):
        if self._anim_after:
            self.after_cancel(self._anim_after)
            self._anim_after = None

    def _update_speed(self, val):
        v = int(float(val))
        self.speed_lbl.config(text=f"Délai : {v}ms")
        self._speed_ms = v

    def _set_status(self, msg, error=False):
        self.status_lbl.config(text=msg, foreground="#e94560" if error else "#888")


# ══════════════════════════════════════════════════════════════
#  POINT D'ENTRÉE
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = App()
    app.mainloop()