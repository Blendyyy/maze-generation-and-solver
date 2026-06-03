"""
agent.py — Maze RL Explorer : logique IA
=========================================
Implémentations RL pour résolution de labyrinthes :
- Dueling Double DQN : état 38 features, PER, soft updates, N-step returns
- PPO : politique stochastique, GAE, clipping surrogate
- Action masking : l'agent ne frappe JAMAIS un mur
- Curriculum learning et mutations dynamiques (aléatoire / portes cycliques)
"""

from dataclasses import dataclass
import os
import time
import json
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

_HERE     = os.path.dirname(os.path.abspath(__file__))
SAVE_PATH = os.path.join(_HERE, "maze_agent.pt")
META_PATH = os.path.join(_HERE, "maze_agent_meta.json")

ACTIONS = [(0, -1), (0, 1), (-1, 0), (1, 0)]   # gauche, droite, haut, bas


# ══════════════════════════════════════════════════════════════
#  CONFIGURATION CENTRALISÉE
# ══════════════════════════════════════════════════════════════

@dataclass
class RLConfig:
    """Hyperparamètres centralisés — modifiez ici pour ajuster l'entraînement."""
    # Réseau
    hidden_size: int = 128
    # Entraînement
    lr: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 50_000
    min_buffer: int = 256
    # Epsilon-greedy (DQN)
    eps_start: float = 1.0
    eps_floor: float = 0.01
    eps_decay: float = 0.003
    # Soft target update — Polyak averaging (remplace le hard update)
    tau: float = 0.005
    # N-step returns : propage les récompenses plus vite dans le labyrinthe
    n_step: int = 3
    # PER — Prioritized Experience Replay
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_frames: int = 100_000
    # PPO
    ppo_lr: float = 3e-4
    ppo_clip: float = 0.2
    ppo_epochs: int = 4
    # Curriculum : (seuil_progress, taille_cols) — None = taille cible
    curriculum_phases: tuple = ((0.0, 5), (0.40, None), (0.75, None))
    mutate_interval: int = 20


# ══════════════════════════════════════════════════════════════
#  UTILITAIRE BFS
# ══════════════════════════════════════════════════════════════

def bfs_distance_map(grid, goal):
    """Distance réelle (en pas) depuis chaque cellule jusqu'au goal."""
    dist  = {goal: 0}
    queue = deque([goal])
    H, W  = len(grid), len(grid[0])
    while queue:
        r, c = queue.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and grid[nr][nc] == 1 and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                queue.append((nr, nc))
    return dist


# ══════════════════════════════════════════════════════════════
#  ENVIRONNEMENT RL
# ══════════════════════════════════════════════════════════════

class MazeEnv:
    """
    État 38 features :
      free[4]    — 1.0 si le voisin est libre, 0.0 sinon
      delta[4]   — delta BFS : +1 vers goal, −1 sinon
      bfs_curr   — distance BFS normalisée (progression globale : 1=départ, 0=goal)
      vis_n[4]   — nb de visites des voisins, normalisé (0–1)
      local[25]  — fenêtre locale 5×5 autour de l'agent (contexte spatial)
    """
    N_ACTIONS        = 4
    MUTATE_INTERVAL  = 20

    MUTATION_STRATEGIES = ("random", "door_cycle")

    def __init__(self, grid, start, goal, dynamic=False, mutation_strategy="random"):
        self.grid      = grid
        self.H, self.W = len(grid), len(grid[0])
        self.start, self.goal = start, goal
        self.dynamic   = dynamic
        self.mutation_strategy = mutation_strategy
        self.dist_map     = bfs_distance_map(grid, goal)
        self.optimal_dist = self.dist_map.get(start, self.H + self.W)
        n_cells = sum(grid[r][c] for r in range(self.H) for c in range(self.W))
        self.MAX_STEPS = max(300, n_cells * 4)
        self.pos   = start
        self.steps = 0
        self.visit_count    = {}
        self._last_mutations = []
        self._doors          = None   # initialisé à la première mutation door_cycle
        self._door_open      = {}

    @property
    def state_size(self):
        return 38   # 13 features globales + 25 fenêtre locale 5×5

    def reset(self):
        self.pos   = self.start
        self.steps = 0
        self.visit_count    = {}
        self._last_mutations = []
        self._doors          = None
        self._door_open      = {}
        return self._state()

    # ── Fenêtre locale 5×5 ─────────────────────────────────
    def _local_view(self, radius=2):
        """Grille binaire 5×5 centrée sur l'agent : 1=libre, 0=mur/hors-grille."""
        r, c = self.pos
        view = np.zeros((2*radius+1, 2*radius+1), dtype=np.float32)
        for dr in range(-radius, radius+1):
            for dc in range(-radius, radius+1):
                nr, nc = r+dr, c+dc
                if 0 <= nr < self.H and 0 <= nc < self.W and self.grid[nr][nc] == 1:
                    view[dr+radius][dc+radius] = 1.0
        return view.flatten()   # 25 features

    # ── État complet (38 features) ─────────────────────────
    def _state(self):
        r, c     = self.pos
        opt      = max(self.optimal_dist, 1)
        bfs_curr = self.dist_map.get(self.pos, self.H + self.W)

        free  = np.zeros(4, dtype=np.float32)
        delta = np.zeros(4, dtype=np.float32)
        vis_n = np.zeros(4, dtype=np.float32)

        for i, (dr, dc) in enumerate(ACTIONS):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.H and 0 <= nc < self.W and self.grid[nr][nc] == 1:
                free[i]  = 1.0
                delta[i] = bfs_curr - self.dist_map.get((nr, nc), self.H + self.W)
                vis_n[i] = min(self.visit_count.get((nr, nc), 0), 10) / 10.0

        bfs_frac = bfs_curr / opt
        local    = self._local_view()
        return np.concatenate([free, delta, [bfs_frac], vis_n, local])  # 38 features

    # ── Pas ────────────────────────────────────────────────
    def step(self, action):
        self._last_mutations = []
        dr, dc = ACTIONS[action]
        r,  c  = self.pos
        nr, nc = r + dr, c + dc
        self.steps += 1

        old_bfs = self.dist_map.get(self.pos, self.H + self.W)

        moved = False
        if 0 <= nr < self.H and 0 <= nc < self.W and self.grid[nr][nc] == 1:
            self.pos = (nr, nc)
            moved    = True

        new_bfs = self.dist_map.get(self.pos, self.H + self.W)

        reward = -0.01
        if not moved:
            reward -= 1.0
        else:
            reward += (old_bfs - new_bfs)
            n_vis   = self.visit_count.get(self.pos, 0)
            reward -= 0.05 * min(n_vis, 10)
            self.visit_count[self.pos] = n_vis + 1

        done = (self.pos == self.goal)
        if done:
            reward += 100.0
        terminated = done or (self.steps >= self.MAX_STEPS)
        if self.steps >= self.MAX_STEPS and not done:
            reward -= 5.0

        if self.dynamic and not terminated and self.steps % self.MUTATE_INTERVAL == 0:
            self._last_mutations = self._mutate()

        return self._state(), reward, terminated

    # ── Mutations ─────────────────────────────────────────

    def _mutate(self):
        """Dispatche vers la stratégie de mutation active."""
        if self.mutation_strategy == "door_cycle":
            return self._mutate_door_cycle()
        return self._mutate_random()

    def _mutate_random(self):
        """Ouvre 1–2 murs et ferme 0–1 passage (stratégie par défaut)."""
        changes = []
        H, W = self.H, self.W

        walls = []
        for r in range(1, H - 1):
            for c in range(1, W - 1):
                if self.grid[r][c] == 0:
                    adj = sum(1 for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]
                              if 0 <= r+dr < H and 0 <= c+dc < W
                              and self.grid[r+dr][c+dc] == 1)
                    if adj >= 2:
                        walls.append((r, c))
        if walls:
            random.shuffle(walls)
            for r, c in walls[:random.randint(1, min(2, len(walls)))]:
                self.grid[r][c] = 1
                changes.append((r, c, 1))

        passages = [(r, c) for r in range(1, H - 1) for c in range(1, W - 1)
                    if self.grid[r][c] == 1
                    and (r, c) not in (self.pos, self.start, self.goal)]
        if passages:
            random.shuffle(passages)
            for r, c in passages[:5]:
                self.grid[r][c] = 0
                if self._is_reachable():
                    changes.append((r, c, 0))
                    break
                self.grid[r][c] = 1

        self.dist_map     = bfs_distance_map(self.grid, self.goal)
        self.optimal_dist = self.dist_map.get(self.start, self.H + self.W)
        return changes

    def _mutate_door_cycle(self):
        """
        Bascule des 'portes' prédéfinies — passages qui s'ouvrent et se ferment
        périodiquement, simulant des obstacles dynamiques réalistes.
        """
        if self._doors is None:
            # Identifier les couloirs (cellules libres avec exactement 2 voisins libres)
            candidates = []
            for r in range(1, self.H - 1):
                for c in range(1, self.W - 1):
                    if self.grid[r][c] == 1 and (r, c) not in (self.start, self.goal):
                        adj = sum(1 for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]
                                  if 0 <= r+dr < self.H and 0 <= c+dc < self.W
                                  and self.grid[r+dr][c+dc] == 1)
                        if adj == 2:
                            candidates.append((r, c))
            random.shuffle(candidates)
            self._doors     = candidates[:min(3, len(candidates))]
            self._door_open = {d: True for d in self._doors}

        changes = []
        for door in self._doors:
            r, c = door
            if (r, c) == self.pos:
                continue
            new_state = not self._door_open[door]
            new_val   = 1 if new_state else 0
            self.grid[r][c] = new_val
            if self._is_reachable():
                self._door_open[door] = new_state
                changes.append((r, c, new_val))
            else:
                self.grid[r][c] = 1 - new_val   # revert : bloquerait l'agent

        self.dist_map     = bfs_distance_map(self.grid, self.goal)
        self.optimal_dist = self.dist_map.get(self.start, self.H + self.W)
        return changes

    def _is_reachable(self):
        """BFS rapide : l'agent peut-il encore atteindre le goal ?"""
        visited = {self.pos}
        q = deque([self.pos])
        while q:
            r, c = q.popleft()
            if (r, c) == self.goal:
                return True
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r + dr, c + dc
                if (0 <= nr < self.H and 0 <= nc < self.W
                        and self.grid[nr][nc] == 1 and (nr, nc) not in visited):
                    visited.add((nr, nc))
                    q.append((nr, nc))
        return False


# ══════════════════════════════════════════════════════════════
#  PRIORITIZED REPLAY BUFFER (PER)
# ══════════════════════════════════════════════════════════════

class PrioritizedReplayBuffer:
    """
    Échantillonnage proportionnel à l'erreur TD (alpha) avec correction
    par importance-sampling weights (beta annealing) pour éviter le biais.
    Environ 2× plus efficace que l'échantillonnage uniforme.
    """

    def __init__(self, capacity=50_000, alpha=0.6, beta_start=0.4, beta_frames=100_000):
        self.capacity     = capacity
        self.alpha        = alpha
        self.beta         = beta_start
        self.beta_incr    = (1.0 - beta_start) / beta_frames
        self.max_priority = 1.0
        self.buffer       = []
        self.priorities   = []
        self.pos          = 0

    def push(self, s, a, r, s2, done):
        transition = (s, a, r, s2, done)
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
            self.priorities.append(self.max_priority)
        else:
            self.buffer[self.pos]     = transition
            self.priorities[self.pos] = self.max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        probs   = np.array(self.priorities, dtype=np.float64) ** self.alpha
        probs  /= probs.sum()
        replace = len(self.buffer) < batch_size
        indices = np.random.choice(len(self.buffer), batch_size, p=probs, replace=replace)
        self.beta = min(1.0, self.beta + self.beta_incr)
        weights  = (len(self.buffer) * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        batch = [self.buffer[i] for i in indices]
        return indices, weights.astype(np.float32), batch

    def update_priorities(self, indices, td_errors):
        for i, err in zip(indices, td_errors):
            p = float(err) + 1e-5
            self.priorities[i] = p
        # max_priority suit le buffer réel (peut redescendre) au lieu de croître
        # indéfiniment — évite de surpondérer les nouvelles transitions à vie.
        self.max_priority = max(self.priorities) if self.priorities else 1.0

    def __len__(self):
        return len(self.buffer)


# ══════════════════════════════════════════════════════════════
#  RÉSEAU DUELING DQN
# ══════════════════════════════════════════════════════════════

class DuelingDQN(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, 64),         nn.ReLU(),
        )
        self.value     = nn.Linear(64, 1)
        self.advantage = nn.Linear(64, action_size)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        h = self.shared(x)
        v = self.value(h)
        a = self.advantage(h)
        return v + a - a.mean(dim=1, keepdim=True)


# ══════════════════════════════════════════════════════════════
#  AGENT DQN
# ══════════════════════════════════════════════════════════════

class DQNAgent:
    """
    Dueling Double DQN avec :
    - Action masking       (ne frappe jamais un mur)
    - Prioritized Replay   (PER — échantillonnage proportionnel à l'erreur TD)
    - Soft target updates  (Polyak averaging, τ=0.005 — plus stable que hard update)
    - N-step returns       (intégrés dans train_agent — propagation plus rapide)
    """

    def __init__(self, state_size, action_size=4, config=None):
        self.cfg         = config or RLConfig()
        self.state_size  = state_size
        self.action_size = action_size
        self.device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.online = DuelingDQN(state_size, action_size, self.cfg.hidden_size).to(self.device)
        self.target = DuelingDQN(state_size, action_size, self.cfg.hidden_size).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = optim.Adam(self.online.parameters(), lr=self.cfg.lr)

        self.buffer = PrioritizedReplayBuffer(
            capacity    = self.cfg.buffer_capacity,
            alpha       = self.cfg.per_alpha,
            beta_start  = self.cfg.per_beta_start,
            beta_frames = self.cfg.per_beta_frames,
        )

        self.steps    = 0
        self.episodes = 0
        self.epsilon   = self.cfg.eps_start
        self.eps_floor = self.cfg.eps_floor
        self.eps_decay = self.cfg.eps_decay

        self.best_success     = 0.0
        self.training_rewards = []

    # ── Décision avec action masking ───────────────────────

    def act(self, state, greedy=False):
        """state[0:4] = free indicators ; masque les murs en exploration et exploitation."""
        valid = [i for i in range(4) if state[i] > 0.5]
        if not valid:
            return random.randint(0, 3)

        if not greedy and random.random() < self.epsilon:
            return random.choice(valid)

        s = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        self.online.eval()
        with torch.no_grad():
            q = self.online(s).squeeze().cpu().numpy()
        self.online.train()

        best_a, best_q = valid[0], q[valid[0]]
        for i in valid[1:]:
            if q[i] > best_q:
                best_a, best_q = i, q[i]
        return best_a

    # ── Apprentissage ──────────────────────────────────────

    def push(self, *args):
        self.buffer.push(*args)

    def train_step(self):
        if len(self.buffer) < self.cfg.min_buffer:
            return None
        self.steps += 1

        indices, weights, batch = self.buffer.sample(self.cfg.batch_size)
        S, A, R, S2, D = zip(*batch)

        S  = torch.tensor(np.array(S),  dtype=torch.float32).to(self.device)
        A  = torch.tensor(A, dtype=torch.long).unsqueeze(1).to(self.device)
        R  = torch.tensor(R, dtype=torch.float32).to(self.device)
        S2 = torch.tensor(np.array(S2), dtype=torch.float32).to(self.device)
        D  = torch.tensor(D, dtype=torch.float32).to(self.device)
        W  = torch.tensor(weights,      dtype=torch.float32).to(self.device)

        self.online.train()
        q_curr = self.online(S).gather(1, A).squeeze()

        with torch.no_grad():
            # Double DQN avec action masking sur l'état suivant
            q_online_next = self.online(S2).clone()
            invalid       = S2[:, :4] < 0.5
            q_online_next[invalid] = float('-inf')
            best_a = q_online_next.argmax(1, keepdim=True)

            q_next = self.target(S2).gather(1, best_a).squeeze()
            q_next[invalid.all(dim=1)] = 0.0

            gamma_n  = self.cfg.gamma ** self.cfg.n_step
            q_target = R + (1 - D) * gamma_n * q_next

        td_errors = (q_curr - q_target).abs().detach().cpu().numpy()
        self.buffer.update_priorities(indices, td_errors)

        # Loss pondérée par les IS weights (correction du biais PER)
        elementwise = F.smooth_l1_loss(q_curr, q_target, reduction='none')
        loss = (W * elementwise).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.optimizer.step()

        # Soft target update — Polyak averaging (τ=0.005, chaque pas)
        for tp, op in zip(self.target.parameters(), self.online.parameters()):
            tp.data.copy_(self.cfg.tau * op.data + (1 - self.cfg.tau) * tp.data)

        return loss.item()

    # ── Sauvegarde / Chargement ────────────────────────────

    def save(self, path=None, meta=None):
        if path is None:
            path = SAVE_PATH
        torch.save({
            "algo_type":    "dqn",
            "online":       self.online.state_dict(),
            "target":       self.target.state_dict(),
            "optimizer":    self.optimizer.state_dict(),
            "steps":        self.steps,
            "episodes":     self.episodes,
            "epsilon":      self.epsilon,
            "best_success": self.best_success,
        }, path)
        meta_path = path.replace(".pt", "_meta.json")
        info = {
            "algo_type":    "dqn",
            "state_size":   self.state_size,
            "action_size":  self.action_size,
            "episodes":     self.episodes,
            "steps":        self.steps,
            "best_success": round(self.best_success, 4),
            "saved_at":     time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if meta:
            info.update(meta)
        with open(meta_path, "w") as f:
            json.dump(info, f, indent=2)
        return path

    def load(self, path=None):
        if path is None:
            path = SAVE_PATH
        if not os.path.exists(path):
            return False
        try:
            ck = torch.load(path, map_location=self.device, weights_only=True)
        except TypeError:
            ck = torch.load(path, map_location=self.device)
        try:
            self.online.load_state_dict(ck["online"])
            self.target.load_state_dict(ck.get("target", ck["online"]))
        except RuntimeError:
            return False   # Incompatibilité de taille (ancien modèle 13-features)
        try:
            self.optimizer.load_state_dict(ck["optimizer"])
        except Exception:
            pass
        self.steps        = ck.get("steps", 0)
        self.episodes     = ck.get("episodes", 0)
        self.epsilon      = ck.get("epsilon", self.eps_floor)
        self.best_success = ck.get("best_success", 0.0)
        self.online.train()
        return True

    @staticmethod
    def model_exists(path=None):
        return os.path.exists(path or SAVE_PATH)

    @staticmethod
    def model_info(path=None):
        meta_path = (path or SAVE_PATH).replace(".pt", "_meta.json")
        if not os.path.exists(meta_path):
            return None
        with open(meta_path) as f:
            return json.load(f)


# ══════════════════════════════════════════════════════════════
#  AGENT PPO
# ══════════════════════════════════════════════════════════════

class PPOAgent:
    """
    Proximal Policy Optimization — politique stochastique directe.

    Avantages vs DQN en environnement dynamique :
    - Apprend une distribution de politiques (meilleure exploration)
    - GAE (Generalized Advantage Estimation) pour variance réduite
    - Clipping du ratio pour mises à jour stables

    Architecture :
    - Acteur  : π(a|s) avec action masking
    - Critique : V(s) pour estimation des avantages
    """

    SAVE_PATH = os.path.join(_HERE, "maze_agent_ppo.pt")

    def __init__(self, state_size, action_size=4, config=None):
        self.cfg          = config or RLConfig()
        self.state_size   = state_size
        self.action_size  = action_size
        self.device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        h = self.cfg.hidden_size
        self.actor = nn.Sequential(
            nn.Linear(state_size, h), nn.ReLU(),
            nn.Linear(h, 64),         nn.ReLU(),
            nn.Linear(64, action_size),
        ).to(self.device)

        self.critic = nn.Sequential(
            nn.Linear(state_size, h), nn.ReLU(),
            nn.Linear(h, 64),         nn.ReLU(),
            nn.Linear(64, 1),
        ).to(self.device)

        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=self.cfg.ppo_lr,
        )

        self.clip_epsilon = self.cfg.ppo_clip
        self.gae_lambda   = 0.95
        self.ppo_epochs   = self.cfg.ppo_epochs
        self.gamma        = self.cfg.gamma

        self.episodes     = 0
        self.steps        = 0
        self.best_success = 0.0
        self.training_rewards = []

        # Attributs fictifs pour compatibilité UI (epsilon non utilisé par PPO)
        self.epsilon   = 0.0
        self.eps_floor = 0.0
        self.eps_decay = 0.0

    def act(self, state, greedy=False):
        """Interface compatible DQN — retourne uniquement l'action."""
        action, _, _ = self.act_with_info(state, greedy=greedy)
        return action

    def act_with_info(self, state, greedy=False):
        """Retourne (action, log_prob, entropy) — utilisé pour la collecte PPO."""
        valid = [i for i in range(4) if state[i] > 0.5]
        if not valid:
            a = random.randint(0, 3)
            return a, torch.tensor(0.0), torch.tensor(0.0)

        s = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.actor(s).squeeze(0)
            mask   = torch.full((self.action_size,), float('-inf'), device=self.device)
            for v in valid:
                mask[v] = 0.0
            logits = logits + mask
            probs  = F.softmax(logits, dim=-1)
            dist   = torch.distributions.Categorical(probs)
            action = probs.argmax() if greedy else dist.sample()
        return action.item(), dist.log_prob(action), dist.entropy()

    def get_value(self, state):
        s = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.critic(s).squeeze().item()

    def compute_gae(self, rewards, values, dones, last_value=0.0):
        """GAE — Generalized Advantage Estimation (réduit variance vs MC)."""
        n          = len(rewards)
        advantages = np.zeros(n, dtype=np.float32)
        gae        = 0.0
        next_val   = last_value

        for t in reversed(range(n)):
            mask       = 1.0 - float(dones[t])
            delta      = rewards[t] + self.gamma * next_val * mask - values[t]
            gae        = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[t] = gae
            next_val   = values[t]

        returns = advantages + np.array(values, dtype=np.float32)
        return returns, advantages

    def update(self, states, actions, old_log_probs, returns, advantages):
        """Mise à jour PPO : clipping surrogate + critique + entropie bonus."""
        S   = torch.tensor(np.array(states),    dtype=torch.float32).to(self.device)
        A   = torch.tensor(actions,              dtype=torch.long).to(self.device)
        OLP = torch.tensor(old_log_probs,        dtype=torch.float32).to(self.device)
        R   = torch.tensor(returns,              dtype=torch.float32).to(self.device)
        ADV = torch.tensor(advantages,           dtype=torch.float32).to(self.device)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)

        for _ in range(self.ppo_epochs):
            logits = self.actor(S)
            # Action masking : invalider les directions bloquées par un mur
            free   = S[:, :4]
            logits = torch.where(free > 0.5, logits, torch.full_like(logits, float('-inf')))
            probs  = F.softmax(logits, dim=-1)
            dist   = torch.distributions.Categorical(probs)
            new_lp = dist.log_prob(A)
            entropy = dist.entropy().mean()

            ratio  = (new_lp - OLP).exp()
            surr1  = ratio * ADV
            surr2  = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * ADV
            actor_loss  = -torch.min(surr1, surr2).mean()

            values_pred = self.critic(S).squeeze()
            critic_loss = F.mse_loss(values_pred, R)

            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.actor.parameters()) + list(self.critic.parameters()), 5.0)
            self.optimizer.step()

    # ── Sauvegarde / Chargement ────────────────────────────

    def save(self, path=None, meta=None):
        if path is None:
            path = self.SAVE_PATH
        torch.save({
            "algo_type":    "ppo",
            "actor":        self.actor.state_dict(),
            "critic":       self.critic.state_dict(),
            "optimizer":    self.optimizer.state_dict(),
            "steps":        self.steps,
            "episodes":     self.episodes,
            "best_success": self.best_success,
        }, path)
        meta_path = path.replace(".pt", "_meta.json")
        info = {
            "algo_type":    "ppo",
            "state_size":   self.state_size,
            "action_size":  self.action_size,
            "episodes":     self.episodes,
            "steps":        self.steps,
            "best_success": round(self.best_success, 4),
            "saved_at":     time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if meta:
            info.update(meta)
        with open(meta_path, "w") as f:
            json.dump(info, f, indent=2)
        return path

    def load(self, path=None):
        if path is None:
            path = self.SAVE_PATH
        if not os.path.exists(path):
            return False
        try:
            ck = torch.load(path, map_location=self.device, weights_only=True)
        except TypeError:
            ck = torch.load(path, map_location=self.device)
        try:
            self.actor.load_state_dict(ck["actor"])
            self.critic.load_state_dict(ck["critic"])
        except RuntimeError:
            return False
        try:
            self.optimizer.load_state_dict(ck["optimizer"])
        except Exception:
            pass
        self.steps        = ck.get("steps", 0)
        self.episodes     = ck.get("episodes", 0)
        self.best_success = ck.get("best_success", 0.0)
        return True

    @staticmethod
    def model_exists():
        return os.path.exists(PPOAgent.SAVE_PATH)

    @staticmethod
    def model_info():
        meta_path = PPOAgent.SAVE_PATH.replace(".pt", "_meta.json")
        if not os.path.exists(meta_path):
            return None
        with open(meta_path) as f:
            return json.load(f)


# ══════════════════════════════════════════════════════════════
#  BOUCLE D'ENTRAÎNEMENT
# ══════════════════════════════════════════════════════════════

def train_agent(episodes, maze_size, progress_queue, stop_event,
                existing_agent=None, checkpoint_path=None,
                generate_maze_fn=None, dynamic=False,
                algo='dqn', mutation_strategy='random'):
    """
    Entraîne un agent DQN ou PPO avec curriculum learning.

    Curriculum :
      0–40 %   : 5×5  (apprend la stratégie de base)
      40–75 %  : 5→N  (généralise progressivement)
      75–100 % : N    (maîtrise la taille cible)

    DQN : N-step returns (n=3) + PER + soft updates
    PPO : collecte un épisode entier, GAE, clipping
    """
    if generate_maze_fn is None:
        raise ValueError("Fournis generate_maze_fn=generate_maze depuis main.py")

    generate_maze  = generate_maze_fn
    target_cols    = max(5, maze_size)
    save_path      = checkpoint_path or SAVE_PATH
    SAVE_INTERVAL  = 100
    TRAIN_STEP_CAP = 800

    cfg  = RLConfig()
    grid, start, goal = generate_maze(5, 5)
    env  = MazeEnv(grid, start, goal, dynamic=dynamic,
                   mutation_strategy=mutation_strategy)

    if existing_agent is not None:
        agent = existing_agent
    elif algo == 'ppo':
        agent = PPOAgent(env.state_size, config=cfg)
    else:
        agent = DQNAgent(env.state_size, config=cfg)

    rewards_history = list(getattr(agent, 'training_rewards', []))
    success_history = []
    EVAL_INTERVAL   = max(20, episodes // 15)
    t_start         = time.perf_counter()

    for ep in range(episodes):
        if stop_event.is_set():
            break

        progress = ep / max(episodes - 1, 1)

        # Curriculum
        if progress < 0.40:
            curr_cols = 5
        elif progress < 0.75:
            t = (progress - 0.40) / 0.35
            curr_cols = int(5 + (target_cols - 5) * t)
        else:
            curr_cols = target_cols
        curr_cols = max(5, curr_cols)

        grid, start, goal = generate_maze(curr_cols, curr_cols)
        env               = MazeEnv(grid, start, goal, dynamic=dynamic,
                                    mutation_strategy=mutation_strategy)
        ep_max_steps      = min(env.MAX_STEPS, TRAIN_STEP_CAP)

        # ── Épisode DQN (N-step returns) ──────────────────
        if algo != 'ppo':
            n_step_buf   = deque(maxlen=cfg.n_step)
            state        = env.reset()
            total_reward = 0.0
            done         = False
            step         = 0

            while not done and step < ep_max_steps:
                action               = agent.act(state)
                next_state, reward, done = env.step(action)

                n_step_buf.append((state, action, reward, next_state, float(done)))
                if len(n_step_buf) == cfg.n_step:
                    R  = sum(cfg.gamma**i * n_step_buf[i][2] for i in range(cfg.n_step))
                    s0, a0 = n_step_buf[0][0], n_step_buf[0][1]
                    sN, dN = n_step_buf[-1][3], n_step_buf[-1][4]
                    agent.push(s0, a0, R, sN, dN)

                agent.train_step()
                state        = next_state
                total_reward += reward
                step         += 1

            # Flush des transitions résiduelles : sans ça, les N-1 derniers
            # pas (dont celui qui atteint le goal, +100) ne sont jamais pushés.
            # En cas de succès ces fenêtres sont terminales (dN=1) → bootstrap
            # annulé, donc le gamma_n fixe de train_step reste exact.
            # Si la deque est pleine, sa fenêtre complète a déjà été pushée
            # par la boucle principale : on l'écarte pour ne pas la dupliquer.
            if len(n_step_buf) == cfg.n_step:
                n_step_buf.popleft()
            while n_step_buf:
                k      = len(n_step_buf)
                R      = sum(cfg.gamma**i * n_step_buf[i][2] for i in range(k))
                s0, a0 = n_step_buf[0][0], n_step_buf[0][1]
                sN, dN = n_step_buf[-1][3], n_step_buf[-1][4]
                agent.push(s0, a0, R, sN, dN)
                agent.train_step()
                n_step_buf.popleft()

            agent.episodes += 1
            agent.epsilon = max(agent.eps_floor, agent.epsilon - agent.eps_decay)

        # ── Épisode PPO (on-policy, trajectoire complète) ─
        else:
            states_buf, actions_buf, log_probs_buf = [], [], []
            values_buf, rewards_buf, dones_buf     = [], [], []

            state        = env.reset()
            total_reward = 0.0
            done         = False
            step         = 0

            while not done and step < ep_max_steps:
                action, lp, _ = agent.act_with_info(state)
                val            = agent.get_value(state)
                next_state, reward, done = env.step(action)

                states_buf.append(state)
                actions_buf.append(action)
                log_probs_buf.append(lp.item())
                values_buf.append(val)
                rewards_buf.append(reward)
                dones_buf.append(done)

                state        = next_state
                total_reward += reward
                step         += 1

            last_val = agent.get_value(state) if not done else 0.0
            returns, advantages = agent.compute_gae(
                rewards_buf, values_buf, dones_buf, last_val)
            agent.update(states_buf, actions_buf, log_probs_buf, returns, advantages)
            agent.steps    += step
            agent.episodes += 1

        rewards_history.append(total_reward)

        # ── Évaluation périodique ──────────────────────────
        success_rate = None
        if (ep + 1) % EVAL_INTERVAL == 0:
            n_eval = 20
            succ   = 0
            for _ in range(n_eval):
                g2, s2, go2 = generate_maze(curr_cols, curr_cols)
                e2  = MazeEnv(g2, s2, go2, dynamic=dynamic,
                              mutation_strategy=mutation_strategy)
                st  = e2.reset()
                for _ in range(min(e2.MAX_STEPS, 1000)):
                    a = agent.act(st, greedy=True)
                    st, _, dn = e2.step(a)
                    if dn and e2.pos == e2.goal:
                        succ += 1
                        break
            success_rate = succ / n_eval

            if success_rate >= agent.best_success:
                agent.best_success = success_rate
                try:
                    pth = (PPOAgent.SAVE_PATH if algo == 'ppo'
                           else save_path)
                    agent.save(pth, meta={"maze_size":    curr_cols,
                                          "success_rate": success_rate})
                except Exception as e:
                    print(f"[WARNING] Auto-save failed: {e}")

            success_history.append((ep + 1, success_rate))

        # ── Sauvegarde régulière ───────────────────────────
        if (ep + 1) % SAVE_INTERVAL == 0:
            try:
                pth = PPOAgent.SAVE_PATH if algo == 'ppo' else save_path
                agent.save(pth)
            except Exception:
                pass

        elapsed  = time.perf_counter() - t_start
        ep_per_s = (ep + 1) / elapsed if elapsed > 0 else 0

        progress_queue.put({
            "ep":              ep + 1,
            "total":           episodes,
            "reward":          total_reward,
            "success_rate":    success_rate,
            "rewards_history": rewards_history,
            "success_history": success_history,
            "curr_size":       curr_cols,
            "ep_per_sec":      ep_per_s,
            "best_success":    agent.best_success,
        })

    agent.training_rewards = rewards_history
    return agent, rewards_history, success_history