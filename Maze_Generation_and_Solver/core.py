"""
core.py — Fonctions de génération et algorithmes classiques
Importé par main.py et benchmark.py pour éviter les imports circulaires.
"""

import random
from collections import deque
from heapq import heappush, heappop


def generate_maze(cols, rows):
    """Génère un labyrinthe parfait via DFS backtracking."""
    W = 2 * cols + 1
    H = 2 * rows + 1
    grid = [[0] * W for _ in range(H)]
    for r in range(rows):
        for c in range(cols):
            grid[2*r+1][2*c+1] = 2

    cr, cc = random.randint(0, rows-1), random.randint(0, cols-1)
    grid[2*cr+1][2*cc+1] = 1
    stack = [(cr, cc)]

    while stack:
        r, c = stack[-1]
        neighbors = []
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[2*nr+1][2*nc+1] == 2:
                neighbors.append((nr, nc))
        if neighbors:
            nr, nc = random.choice(neighbors)
            grid[2*nr+1][2*nc+1] = 1
            grid[2*r+1+nr-r][2*c+1+nc-c] = 1
            stack.append((nr, nc))
        else:
            stack.pop()

    entry_col = random.randint(0, cols-1)
    exit_col  = random.randint(0, cols-1)
    grid[0][2*entry_col+1] = 1
    grid[H-1][2*exit_col+1] = 1
    return grid, (0, 2*entry_col+1), (H-1, 2*exit_col+1)


def get_neighbors(grid, r, c):
    H, W = len(grid), len(grid[0])
    return [(r+dr, c+dc) for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]
            if 0 <= r+dr < H and 0 <= c+dc < W and grid[r+dr][c+dc] == 1]


def bfs(grid, start, goal):
    q = deque([start])
    came_from = {start: None}
    visited = []
    while q:
        node = q.popleft()
        visited.append(node)
        if node == goal:
            break
        for nb in get_neighbors(grid, *node):
            if nb not in came_from:
                came_from[nb] = node
                q.append(nb)
    if goal not in came_from:
        return None, visited
    path, cur = [], goal
    while cur: path.append(cur); cur = came_from[cur]
    return list(reversed(path)), visited


def dfs(grid, start, goal):
    stack = [start]
    came_from = {start: None}
    visited = []
    seen = {start}
    while stack:
        node = stack.pop()
        visited.append(node)
        if node == goal:
            break
        for nb in sorted(get_neighbors(grid, *node)):
            if nb not in seen:
                seen.add(nb); came_from[nb] = node; stack.append(nb)
    if goal not in came_from:
        return None, visited
    path, cur = [], goal
    while cur: path.append(cur); cur = came_from[cur]
    return list(reversed(path)), visited


def astar(grid, start, goal):
    def h(a): return abs(a[0]-goal[0]) + abs(a[1]-goal[1])
    heap = [(h(start), 0, start)]
    came_from = {start: None}
    g = {start: 0}
    closed = set()
    visited = []
    while heap:
        _, cost, node = heappop(heap)
        if node in closed: continue
        closed.add(node); visited.append(node)
        if node == goal: break
        for nb in get_neighbors(grid, *node):
            ng = cost + 1
            if nb not in g or ng < g[nb]:
                g[nb] = ng; came_from[nb] = node
                heappush(heap, (ng + h(nb), ng, nb))
    if goal not in came_from:
        return None, visited
    path, cur = [], goal
    while cur: path.append(cur); cur = came_from[cur]
    return list(reversed(path)), visited
