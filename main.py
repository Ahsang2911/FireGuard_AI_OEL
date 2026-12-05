# FireGuard AI - Module 4: the main program (menu, one emergency, several emergencies, blocked road, experiments)
import os
import copy
import random
import itertools
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"       # hide TensorFlow's long start-up messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import agent_search as a        # Module 1: map, search, agent
import data_ml                  # Module 2: KNN and K-Means
import neural_network as nn     # Module 3: neural networks

BASE_DIR = os.path.dirname(os.path.abspath(__file__))    # the folder where main.py lives
ALPHA = 3                       # how strongly danger counts when choosing a route
WEATHERS = ["Clear", "Rain", "Fog", "Storm"]
EMERGENCY_TYPES = ["Building Fire", "Vehicle Fire", "Gas Leak", "Rescue"]
TIMES_OF_DAY = ["Morning", "Afternoon", "Evening", "Night"]
LAYOUTS = {"1": ("Open City", a.layout_1), "2": ("Maze City", a.layout_2), "3": ("Unreachable", a.layout_3)}


# ---------- asking the user ----------
def ask_choice(prompt, options):
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    while True:
        text = input(prompt + " (number): ").strip()
        if text.isdigit() and 1 <= int(text) <= len(options):
            return options[int(text) - 1]
        print("Please type a number from the list.")


def ask_number(prompt, low, high):
    while True:
        text = input(f"{prompt} ({low} to {high}): ").strip()
        if text.isdigit() and low <= int(text) <= high:
            return int(text)
        print(f"Please type a number from {low} to {high}.")


def ask_cell(prompt, grid):
    while True:
        parts = input(prompt + " (row column, for example 8 8): ").split()
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            cell = (int(parts[0]), int(parts[1]))
            if cell[0] < grid.size and cell[1] < grid.size:
                if cell in grid.blocked:
                    print("That cell is a blocked road. Choose another cell.")
                else:
                    return cell
                continue
        print(f"Type two numbers from 0 to {grid.size - 1}.")


# ---------- using the models ----------
def map_to_model_inputs(grid):
    """Turns the map's road costs into the traffic level and road condition the models know."""
    traffic = np.minimum(10, grid.road_cost * 2)
    road = np.where(grid.road_cost >= 4, "Poor", "Average").astype(object)
    return traffic, road


def predict_at(grid, cell, weather, emergency_type, time_of_day):
    traffic, road = map_to_model_inputs(grid)
    record = {"location_x": cell[0], "location_y": cell[1], "traffic_level": int(traffic[cell]),
              "weather": weather, "road_condition": str(road[cell]),
              "emergency_type": emergency_type, "time_of_day": time_of_day}
    return nn.predict_emergency(record), data_ml.predict_new(record)


def risk_for_every_cell(grid, weather, emergency_type, time_of_day):
    traffic, road = map_to_model_inputs(grid)
    return nn.predict_grid(traffic=traffic, road=road, weather=weather,
                           emergency_type=emergency_type, time_of_day=time_of_day)["risk_score"]


# ---------- routes ----------
def find_routes(grid, goal, risk_score, start=None):
    """Returns the plain shortest route and the risk-aware route (both found with A*)."""
    grid.risk_penalty = {}
    plain = a.astar(grid, start=start, goal=goal)
    grid.risk_penalty = {(r, c): ALPHA * float(risk_score[r][c])
                         for r in range(grid.size) for c in range(grid.size)}
    safe = a.astar(grid, start=start, goal=goal)
    grid.risk_penalty = {}
    return plain, safe


def road_cost_of(grid, path):
    return sum(int(grid.road_cost[c]) for c in path[1:])


def total_risk_of(risk_score, path):
    return round(sum(float(risk_score[r][c]) for r, c in path[1:]), 2)


def show_route_table(grid, risk_score, plain, safe):
    print("\n------------- ROUTES -------------")
    print(f"{'':18}{'Steps':>7}{'Road cost':>11}{'Total risk':>12}{'Cells checked':>15}{'Time (ms)':>11}")
    for label, r in (("Shortest route", plain), ("Risk-aware route", safe)):
        print(f"{label:18}{r['steps']:>7}{road_cost_of(grid, r['path']):>11}"
              f"{total_risk_of(risk_score, r['path']):>12}{r['nodes_explored']:>15}{r['time_ms']:>11.3f}")
    if plain["path"] == safe["path"]:
        print("Both routes are the same here: no safer route exists for this emergency.")


def draw_routes(grid, risk_score, plain, safe, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    a.plot_route(grid, plain["path"],
                 f"Shortest route\n{plain['steps']} steps | total risk {total_risk_of(risk_score, plain['path'])}", axes[0])
    a.plot_route(grid, safe["path"],
                 f"Risk-aware route\n{safe['steps']} steps | total risk {total_risk_of(risk_score, safe['path'])}", axes[1])
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.text(0.5, 0.01, "green dot = fire station  |  blue star = emergency  |  black = blocked road  |  orange = heavy traffic  |  red line = route",
             ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    plt.show()


# ---------- menu option: one emergency ----------
def handle_one_emergency(grid):
    print("\n--- One emergency ---")
    goal = ask_cell("Emergency location", grid)
    emergency_type = ask_choice("Emergency type", EMERGENCY_TYPES)
    weather = ask_choice("Weather", WEATHERS)
    time_of_day = ask_choice("Time of day", TIMES_OF_DAY)

    nn_result, knn_result = predict_at(grid, goal, weather, emergency_type, time_of_day)
    print("\n------------- PREDICTION -------------")
    print(f"Neural network : {nn_result['risk_level']} risk (score {nn_result['risk_score']} of 2), "
          f"about {nn_result['response_time_min']} minutes")
    print(f"KNN            : {knn_result['risk_level']} risk (score {knn_result['risk_score']} of 2), "
          f"about {knn_result['response_time_min']} minutes")
    print(f"Area type      : {knn_result['cluster_name']}")

    risk_score = risk_for_every_cell(grid, weather, emergency_type, time_of_day)
    plain, safe = find_routes(grid, goal, risk_score)
    if not plain["found"]:
        print("\nNo route found: the emergency cannot be reached on this map.")
        return
    show_route_table(grid, risk_score, plain, safe)
    draw_routes(grid, risk_score, plain, safe, f"{grid.name} | {weather}, {emergency_type}, {time_of_day}")


# ---------- menu option: several emergencies ----------
LEG_COLORS = ["red", "blue", "purple", "teal", "magenta"]


def handle_several_emergencies(grid):
    print("\n--- Several emergencies (priority order) ---")
    weather = ask_choice("Weather (same for all)", WEATHERS)
    time_of_day = ask_choice("Time of day (same for all)", TIMES_OF_DAY)
    count = ask_number("How many emergencies", 3, 5)

    emergencies = []
    for number in range(1, count + 1):
        print(f"\nEmergency {number}")
        cell = ask_cell("  Location", grid)
        emergency_type = ask_choice("  Type", EMERGENCY_TYPES)
        nn_result, _ = predict_at(grid, cell, weather, emergency_type, time_of_day)
        emergencies.append({"cell": cell, "type": emergency_type, "risk_level": nn_result["risk_level"],
                            "risk_score": nn_result["risk_score"], "time": nn_result["response_time_min"]})

    # priority rule: highest risk first; if the risk is equal, the shorter predicted time first
    order = sorted(emergencies, key=lambda e: (-e["risk_score"], e["time"]))

    position, legs, rows = grid.start, [], []
    for rank, e in enumerate(order, 1):
        risk_score = risk_for_every_cell(grid, weather, e["type"], time_of_day)
        plain, safe = find_routes(grid, e["cell"], risk_score, start=position)
        if not safe["found"]:
            rows.append((rank, e, None, None))
            continue
        rows.append((rank, e, safe["steps"], total_risk_of(risk_score, safe["path"])))
        legs.append((rank, e, safe["path"]))
        position = e["cell"]

    print("\n------------- VISITING ORDER -------------")
    print(f"{'#':<3}{'Location':<11}{'Type':<15}{'Risk':<8}{'Score':>6}{'Pred. time':>12}{'Steps':>9}{'Route risk':>12}")
    for rank, e, steps, route_risk in rows:
        ok = steps is not None
        print(f"{rank:<3}{str(e['cell']):<11}{e['type']:<15}{e['risk_level']:<8}{e['risk_score']:>6}"
              f"{e['time']:>12}{(steps if ok else 'cut off'):>9}{(route_risk if ok else '-'):>12}")
    total_steps = sum(steps for _, _, steps, _ in rows if steps is not None)
    print(f"Total steps for the whole trip: {total_steps}")
    if len(legs) < len(rows):
        print("Some emergencies cannot be reached on this map and were skipped.")
    if not legs:
        return

    original_goal = grid.goal
    grid.goal = legs[0][1]["cell"]          # the map draws the goal star here
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    a.plot_route(grid, None, f"{grid.name} | visiting order (risk-aware routes)", ax)
    for rank, e, path in legs:
        ax.plot([p[1] for p in path], [p[0] for p in path], color=LEG_COLORS[(rank - 1) % 5], linewidth=2.5,
                label=f"{rank}: {e['type']} at {e['cell']} ({e['risk_level']})")
        ax.text(e["cell"][1], e["cell"][0], str(rank), color="white", fontsize=11, fontweight="bold",
                ha="center", va="center", bbox=dict(boxstyle="circle", fc=LEG_COLORS[(rank - 1) % 5]))
    ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.5), fontsize=9)
    fig.tight_layout()
    plt.show()
    grid.goal = original_goal


# ---------- menu option: a road gets blocked during the trip ----------
def handle_blocked_road(grid):
    print("\n--- A road gets blocked during the trip ---")
    goal = ask_cell("Emergency location", grid)
    emergency_type = ask_choice("Emergency type", EMERGENCY_TYPES)
    weather = ask_choice("Weather", WEATHERS)
    time_of_day = ask_choice("Time of day", TIMES_OF_DAY)

    risk_score = risk_for_every_cell(grid, weather, emergency_type, time_of_day)
    plain, safe = find_routes(grid, goal, risk_score)
    if not safe["found"]:
        print("\nNo route found: the emergency cannot be reached on this map.")
        return
    route = safe["path"]
    if len(route) < 5:
        print("\nThe route is too short to block a road on it. Choose a farther emergency.")
        return

    step = ask_number("After how many steps does a road get blocked", 1, len(route) - 4)
    obstacle = route[step + 2]                  # a cell on the planned route, a little ahead of the engine

    trip_grid = copy.deepcopy(grid)             # work on a copy, so the real map is not changed
    trip_grid.goal = goal
    trip_grid.risk_penalty = {(r, c): ALPHA * float(risk_score[r][c])
                              for r in range(grid.size) for c in range(grid.size)}
    agent = a.FireEngineAgent(trip_grid)
    plans = {"count": 0}
    original_plan = agent.plan
    def counting_plan(algorithm="A*"):
        plans["count"] += 1
        return original_plan(algorithm)
    agent.plan = counting_plan
    trip = agent.run("A*", new_obstacles={step: obstacle})

    print("\n------------- TRIP -------------")
    print(f"Planned route : {len(route) - 1} steps, road cost {road_cost_of(grid, route)}")
    print(f"At step {step} the road at {obstacle} was blocked.")
    if trip is None:
        print("The agent re-planned, but no other route exists: the emergency is cut off.")
        return
    travelled = trip["travelled"]
    print(f"The agent saw the blocked road and re-planned {plans['count'] - 1} time(s).")
    print(f"Real trip     : {len(travelled) - 1} steps, road cost {road_cost_of(grid, travelled)}")
    print(f"Memory        : blocked roads seen {sorted(agent.memory['blocked_roads'])}, "
          f"last action {agent.memory['last_action']}")

    before = copy.deepcopy(grid)
    before.goal = goal
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    a.plot_route(before, route, f"BEFORE: planned route ({len(route) - 1} steps)", axes[0])
    axes[0].scatter(obstacle[1], obstacle[0], marker="X", s=260, color="magenta", edgecolors="white", zorder=5)
    a.plot_route(trip_grid, travelled, f"AFTER: new road blocked, agent re-planned ({len(travelled) - 1} steps)", axes[1])
    axes[1].scatter(obstacle[1], obstacle[0], marker="X", s=260, color="magenta", edgecolors="white", zorder=5)
    fig.suptitle(f"{grid.name} | magenta X = road that got blocked", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    plt.show()


# ---------- menu option: experiments ----------
def run_experiments():
    print("\n--- Experiments: shortest route vs risk-aware route ---")
    runs = ask_number("Runs per layout", 10, 30)
    results_dir = os.path.join(BASE_DIR, "results")
    graphs_dir = os.path.join(BASE_DIR, "graphs")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)

    # the same random conditions are used on every layout, so the comparison is fair
    combos = list(itertools.product(WEATHERS, EMERGENCY_TYPES, TIMES_OF_DAY))
    scenarios = [combos[i] for i in random.Random(42).sample(range(len(combos)), runs)]

    rows = []
    for name, builder in LAYOUTS.values():
        grid = builder()
        for run_number, (weather, emergency_type, time_of_day) in enumerate(scenarios, 1):
            risk_score = risk_for_every_cell(grid, weather, emergency_type, time_of_day)
            plain, safe = find_routes(grid, grid.goal, risk_score)
            row = {"layout": grid.name, "run": run_number, "weather": weather,
                   "emergency_type": emergency_type, "time_of_day": time_of_day,
                   "route_found": plain["found"],
                   "routes_differ": bool(plain["found"] and plain["path"] != safe["path"])}
            for label, r in (("shortest", plain), ("risk_aware", safe)):
                found = r["found"]
                row[f"{label}_steps"] = r["steps"] if found else np.nan
                row[f"{label}_road_cost"] = road_cost_of(grid, r["path"]) if found else np.nan
                row[f"{label}_risk"] = total_risk_of(risk_score, r["path"]) if found else np.nan
                row[f"{label}_cells_checked"] = r["nodes_explored"]
                row[f"{label}_time_ms"] = round(r["time_ms"], 3)
            rows.append(row)
    runs_df = pd.DataFrame(rows)

    summary = runs_df.groupby("layout", sort=False).agg(
        runs=("run", "count"), routes_found=("route_found", "sum"), routes_differ=("routes_differ", "sum"),
        shortest_steps=("shortest_steps", "mean"), risk_aware_steps=("risk_aware_steps", "mean"),
        shortest_road_cost=("shortest_road_cost", "mean"), risk_aware_road_cost=("risk_aware_road_cost", "mean"),
        shortest_risk=("shortest_risk", "mean"), risk_aware_risk=("risk_aware_risk", "mean"),
        shortest_cells=("shortest_cells_checked", "mean"), risk_aware_cells=("risk_aware_cells_checked", "mean"),
        shortest_ms=("shortest_time_ms", "mean"), risk_aware_ms=("risk_aware_time_ms", "mean")).round(2)
    summary["risk_reduction_percent"] = ((summary["shortest_risk"] - summary["risk_aware_risk"])
                                         / summary["shortest_risk"] * 100).round(1)

    runs_df.to_csv(os.path.join(results_dir, "experiment_runs.csv"), index=False)
    summary.to_csv(os.path.join(results_dir, "experiment_summary.csv"))
    print(f"\n------------- RESULTS: average over {runs} runs per layout -------------")
    print(summary.T.to_string(float_format=lambda v: f"{v:g}"))
    print("\nSaved: results/experiment_runs.csv and results/experiment_summary.csv")

    labels = [n.split(" - ")[1] for n in summary.index]
    x = np.arange(len(summary))
    width = 0.38
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, (title, shortest_col, safe_col) in zip(axes, [
            ("Total risk along the route", "shortest_risk", "risk_aware_risk"),
            ("Road cost", "shortest_road_cost", "risk_aware_road_cost"),
            ("Cells checked by A*", "shortest_cells", "risk_aware_cells")]):
        ax.bar(x - width / 2, summary[shortest_col].fillna(0), width, label="Shortest route", color="tab:gray")
        ax.bar(x + width / 2, summary[safe_col].fillna(0), width, label="Risk-aware route", color="tab:red")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        for i, found in enumerate(summary["routes_found"]):
            if found == 0 and shortest_col != "shortest_cells":
                ax.text(i, 0, "no route", ha="center", va="bottom", color="red", fontsize=10)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=2, fontsize=10)
    fig.suptitle(f"Shortest vs risk-aware route: average of {runs} runs per layout", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0.07, 1, 0.93])
    fig.savefig(os.path.join(graphs_dir, "experiment_comparison.png"), dpi=120)
    print("Saved: graphs/experiment_comparison.png")
    plt.show()


# ---------- main menu ----------
def main():
    grid = a.layout_1()
    while True:
        print("\n========== FireGuard AI: Fire and Rescue ==========")
        print(f"Current layout: {grid.name}")
        print(" 1. Choose a city layout")
        print(" 2. Handle one emergency")
        print(" 3. Handle several emergencies (priority order)")
        print(" 4. A road gets blocked during the trip (re-planning)")
        print(" 5. Run experiments (3 layouts)")
        print(" 0. Exit")
        choice = input("Choose an option: ").strip()
        if choice == "1":
            name = ask_choice("Layout", [v[0] for v in LAYOUTS.values()])
            grid = next(v[1] for v in LAYOUTS.values() if v[0] == name)()
        elif choice == "2":
            handle_one_emergency(grid)
        elif choice == "3":
            handle_several_emergencies(grid)
        elif choice == "4":
            handle_blocked_road(grid)
        elif choice == "5":
            run_experiments()
        elif choice == "0":
            print("Goodbye.")
            break
        else:
            print("Please choose a number from the menu.")


if __name__ == "__main__":
    main()