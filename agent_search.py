# Cells are (row, column). Module 2 uses the same order: x = row, y = column.

# ===== FireGuard AI - Part 1 (SHORT VERSION) : ek hi cell mein chalayein =====
import time, heapq                      # time = execution time, heapq = A* ki priority queue
from collections import deque           # deque = BFS ki queue
import numpy as np                      # grid banane ke liye
import pandas as pd                     # comparison table ke liye
import matplotlib.pyplot as plt         # drawing ke liye

# ---------- 1. GRID (map) ----------
class Grid:
    def __init__(self, size, start, goal, name="Layout"):
        self.size, self.start, self.goal, self.name = size, start, goal, name  # basic info
        self.road_cost = np.ones((size, size), dtype=int)   # har road ki cost 1
        self.blocked = set()                                # band roads ka set
        self.risk_penalty = {}                              # Part 4 yahan ML ka risk daalega

    def move_cost(self, cell):                              # cell mein jaane ki cost
        return int(self.road_cost[cell]) + self.risk_penalty.get(cell, 0)  # road cost + risk

    def neighbors(self, cell):                              # agent kahan ja sakta hai?
        r, c = cell
        out = []
        for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]:   # up, right, down, left
            n = (r + dr, c + dc)
            if 0 <= n[0] < self.size and 0 <= n[1] < self.size and n not in self.blocked:
                out.append(n)                               # grid ke andar aur band nahi
        return out

# ---------- 2. HELPERS ----------
def make_result(grid, parent, goal, explored, t0, name):
    path = None
    if goal in parent:                                      # goal tak pahunche?
        path = [goal]
        while parent[path[-1]] is not None:                 # peeche chal kar route banao
            path.append(parent[path[-1]])
        path.reverse()                                      # start -> goal order
    return {"algorithm": name, "found": path is not None, "path": path,
            "cost": sum(grid.move_cost(c) for c in path[1:]) if path else None,
            "steps": len(path) - 1 if path else None,
            "nodes_explored": explored, "time_ms": (time.perf_counter() - t0) * 1000}

# ---------- 3. BFS, DFS, A* ----------
def bfs(grid, start=None, goal=None):
    start, goal = start or grid.start, goal or grid.goal
    t0, queue, parent, explored = time.perf_counter(), deque([start]), {start: None}, 0
    while queue:
        cur = queue.popleft()                               # sab se purana cell (queue)
        explored += 1
        if cur == goal: break                               # aag mil gayi
        for n in grid.neighbors(cur):
            if n not in parent:                             # pehli dafa dekha
                parent[n] = cur
                queue.append(n)
    return make_result(grid, parent, goal, explored, t0, "BFS")

def dfs(grid, start=None, goal=None):
    start, goal = start or grid.start, goal or grid.goal
    t0, stack, parent, seen, explored = time.perf_counter(), [start], {start: None}, set(), 0
    while stack:
        cur = stack.pop()                                   # sab se naya cell (stack)
        if cur in seen: continue                            # pehle dekha ho to skip
        seen.add(cur)
        explored += 1
        if cur == goal: break
        for n in grid.neighbors(cur):
            if n not in seen:
                parent[n] = cur
                stack.append(n)
    return make_result(grid, parent, goal, explored, t0, "DFS")

def astar(grid, start=None, goal=None):
    start, goal = start or grid.start, goal or grid.goal
    h = lambda c: abs(c[0] - goal[0]) + abs(c[1] - goal[1])  # goal tak andaza (Manhattan)
    t0, parent, g, seen, explored = time.perf_counter(), {start: None}, {start: 0}, set(), 0
    heap = [(h(start), 0, start)]                           # (f, tie-breaker, cell)
    while heap:
        _, _, cur = heapq.heappop(heap)                     # sab se kam f = g + h wala cell
        if cur in seen: continue
        seen.add(cur)
        explored += 1
        if cur == goal: break
        for n in grid.neighbors(cur):
            new_g = g[cur] + grid.move_cost(n)              # cur ke raaste se n ki cost
            if n not in g or new_g < g[n]:                  # naya ya sasta raasta
                g[n], parent[n] = new_g, cur
                heapq.heappush(heap, (new_g + h(n), len(g), n))
    return make_result(grid, parent, goal, explored, t0, "A*")

ALGORITHMS = {"BFS": bfs, "DFS": dfs, "A*": astar}          # naam se algorithm chunne ke liye

# ---------- 4. INTELLIGENT AGENT (memory ke saath) ----------
class FireEngineAgent:
    def __init__(self, grid):
        self.grid, self.position = grid, grid.start         # agent ka environment aur jagah
        self.memory = {"visited": {grid.start},             # jahan gaya
                       "blocked_roads": set(),              # jo band roads dekhin
                       "last_action": None}                 # aakhri move

    def observe(self):                                      # aas paas ki band roads yaad karo
        r, c = self.position
        for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
            if (r + dr, c + dc) in self.grid.blocked:
                self.memory["blocked_roads"].add((r + dr, c + dc))

    def plan(self, algorithm="A*"):                         # abhi ki jagah se route banao
        return ALGORITHMS[algorithm](self.grid, self.position, self.grid.goal)

    def move_to(self, cell):                                # ek move karo aur memory update
        d = (cell[0] - self.position[0], cell[1] - self.position[1])
        self.memory["last_action"] = {(-1, 0): "UP", (0, 1): "RIGHT", (1, 0): "DOWN", (0, -1): "LEFT"}[d]
        self.position = cell
        self.memory["visited"].add(cell)

    def run(self, algorithm="A*", new_obstacles=None):      # goal tak jao, obstacle aaye to re-plan
        new_obstacles = new_obstacles or {}                 # {step: cell}
        route = self.plan(algorithm)["path"]
        if route is None: return None                       # route hi nahi hai
        travelled, step = [self.position], 0
        while self.position != self.grid.goal:
            step += 1
            if step in new_obstacles:
                self.grid.blocked.add(new_obstacles[step])  # naya obstacle aa gaya
            self.observe()
            nxt = route[route.index(self.position) + 1]
            if nxt in self.grid.blocked:                    # raasta band? re-plan!
                route = self.plan(algorithm)["path"]
                if route is None: return None
                nxt = route[1]
            self.move_to(nxt)
            travelled.append(nxt)
        return {"travelled": travelled}

# ---------- 5. TEEN LAYOUTS ----------
def layout_1():                                             # khula shehar
    g = Grid(10, (0, 0), (8, 8), "Layout 1 - Open City")
    g.blocked |= {(1,1),(2,1),(3,1),(3,2),(3,3),(5,5),(5,6),(6,5),(7,3),(7,4)}  # band roads
    for c in [(0,4),(1,4),(2,4),(4,4),(4,5),(4,6)]: g.road_cost[c] = 4          # traffic roads
    return g

def layout_2():
    g = Grid(10, (0, 0), (9, 9), "Layout 2 - Maze City")
    for r in range(1, 9, 2):
        g.blocked |= {(r, c) for c in range(10)}
        g.blocked.discard((r, 9 if (r // 2) % 2 == 0 else 0))
    for c in [(0,5),(0,6),(2,5),(2,6),(4,5),(4,6)]: g.road_cost[c] = 5
    return g

def layout_3():                                             # UNREACHABLE: aag ke charon taraf band
    g = Grid(10, (0, 0), (8, 8), "Layout 3 - Unreachable")
    g.blocked |= {(7,8),(8,7),(9,8),(8,9)}
    return g

def get_layouts(): return [layout_1(), layout_2(), layout_3()]  # Part 4 yahi use karegi

# ---------- 6. DRAWING ----------
def plot_route(grid, path=None, title="", ax=None):
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    img = grid.road_cost.astype(float)
    for c in grid.blocked: img[c] = np.nan                  # band roads kali
    cmap = plt.cm.YlOrBr.copy(); cmap.set_bad("black")
    ax.imshow(img, cmap=cmap, vmin=1, vmax=6)
    if path: ax.plot([p[1] for p in path], [p[0] for p in path], "r-", linewidth=2.5)  # laal route
    ax.scatter(grid.start[1], grid.start[0], c="green", s=150, zorder=3)               # start
    ax.scatter(grid.goal[1], grid.goal[0], c="blue", s=200, marker="*", zorder=3)      # aag
    ax.set_title(title)

# ---------- 7. TEST: BFS vs DFS vs A* ----------
def main():
    rows = []
    for g in get_layouts():
        results = [bfs(g), dfs(g), astar(g)]
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))         # teeno algorithms ek row mein
        for ax, r in zip(axes, results):
            plot_route(g, r["path"], f"{r['algorithm']} | cost={r['cost']} | explored={r['nodes_explored']}", ax)
            rows.append({"Layout": g.name, "Algorithm": r["algorithm"], "Found": r["found"], "Steps": r["steps"],
                         "Cost": r["cost"], "Nodes Explored": r["nodes_explored"], "Time (ms)": round(r["time_ms"], 4)})
        fig.suptitle(g.name); plt.show()
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))                         # comparison table
    table.to_csv("search_comparison.csv", index=False)          # report ke liye save

    # ---------- 8. AGENT DEMO: naya obstacle -> re-plan ----------
    g = layout_1(); agent = FireEngineAgent(g)
    first = astar(g)["path"]                                    # obstacle se pehle ka route
    trip = agent.run("A*", new_obstacles={2: first[4]})         # step 2 par raasta band
    print("Memory -> blocked roads:", agent.memory["blocked_roads"])
    print("Memory -> last action:", agent.memory["last_action"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    plot_route(layout_1(), first, "BEFORE obstacle", axes[0])
    plot_route(g, trip["travelled"], "AFTER re-planning", axes[1]); plt.show()


if __name__ == "__main__":
    main()