"""
PS04 - Autonomous disaster-rescue robot: Greedy Best-First Search (GBFS) and A* on a risk grid.
Group G164, registration 2025ac0587.

Single-file program (as required by the assignment). Sections:
  1. Configuration (transition costs from the assignment; movement order; defaults)
  2. Input parser (tolerant format, described below)
  3. Grid model
  4. Bounded data structures (OPEN and CLOSED raise messages when full or empty)
  5. Heuristics h1 (Manhattan) and h2 (risk-aware regional)
  6. GBFS (h1 or h2) and A* (h1), with per-iteration logs; Dijkstra reference for optimality
  7. Metrics, route rendering, heatmaps, images
  8. Multiple-survivor rescue (nearest-first) and reports
  9. Self-tests (boundary, error and correctness checks)
 10. Alternative model (adjacency list), complexity experiments
 11. Command line

RUN:   python PS04.py                              reads inputPS04.txt, writes outputPS04.txt
       python PS04.py --input in.txt --output out.txt
       python PS04.py --selftest                   boundary, error and correctness tests only
       python PS04.py --experiments                complexity study on random grids
       python PS04.py --repeats 30                 timing: median of 30 runs (logging off)

Coordinates: (x, y) = (column, row). Origin (0, 0) is the top-left cell. North = row - 1.

DEFINITIONS (used for every algorithm, so the evaluation is consistent):
  nodes expanded   = nodes moved from OPEN to CLOSED, including the goal node (goal test on removal)
  nodes generated  = nodes inserted into OPEN, including the start node
  memory           = maximum of |OPEN| + |CLOSED|, sampled after every expansion
  execution time   = median of N repeated runs with per-iteration logging switched off
  path cost        = sum of the transition costs of the cells entered (the start cell is not counted)
  path length      = number of moves
  hazard cells     = fire (F) and gas (G) cells entered on the route
  risk cost        = sum of the transition costs of the hazard cells entered (F = 7, G = 5)

INPUT FORMAT (tolerant; lines starting with # are comments; keys are case-insensitive):
    rows: 8                  optional; must match the grid if given
    cols: 8                  optional (also accepted: columns:)
    grid:                    followed by one line per row; cells separated by spaces or commas, or
                             written together ("S..F...."); an optional "0:" or "0" row label is accepted.
    S . . F . . . .          The "grid:" line itself is optional: plain rows of symbols are recognised.
    ...
    start: 0,0               optional; default is the S cell in the grid
    survivors: (7,6)         one or more (x,y) pairs; default is the E cells in the grid
    capacity: 64             optional OPEN and CLOSED capacity; default = rows x cols
    costs: . 1 G 5 F 7 X inf   optional overrides of transition costs (must be positive)

SYMBOLS: S = robot start, E = survivor, . = safe corridor (cost 1), G = gas leakage (cost 5),
         F = fire (cost 7), X = collapsed / inaccessible (not traversable).

OUTPUT: outputPS04.txt (full iteration logs, route visuals, metrics, answers) and a console summary;
        PNG images (initial environment, routes, heatmaps) beside the output file.
"""

import argparse
import heapq
import math
import os
import re
import statistics
import sys
import time

# ---------------------------------------------------------------- 1. configuration
# Transition costs from the assignment (may be overridden in the input with a "costs:" line).
DEFAULT_COSTS = {".": 1, "S": 1, "E": 1, "G": 5, "F": 7, "X": math.inf}
HAZARD_SYMBOLS = {"G": "gas", "F": "fire"}
ALLOWED_SYMBOLS = set(DEFAULT_COSTS)
KEYS = {"rows", "cols", "columns", "grid", "start", "survivor", "survivors", "capacity", "costs"}

# Movement order and tie-break priority from the assignment: East, North, West, South.
DIRECTIONS = [("East", 1, 0), ("North", 0, -1), ("West", -1, 0), ("South", 0, 1)]

ALGORITHMS = [
    ("GBFS-h1", "gbfs", "h1"),
    ("GBFS-h2", "gbfs", "h2"),
    ("A*-h1", "astar", "h1"),
]


# ---------------------------------------------------------------- 2. input parser
def _pairs(text):
    """Integer (x, y) pairs in a text such as '(7,6) (1, 2)' or '7 6'."""
    return [(int(a), int(b)) for a, b in re.findall(r"(-?\d+)\s*,?\s*(-?\d+)", text)]


def _row_tokens(line):
    """Split one grid line into cell tokens. 'S . . F' and 'S,.,.,F' give one token per cell; a run with
    no separators such as 'S..F' is split into single characters. An 'N:' row label is removed."""
    line = re.sub(r"^\d+\s*:", "", line).strip()
    tokens = [t for t in re.split(r"[\s,]+", line) if t]
    if len(tokens) == 1 and len(tokens[0]) > 1 and all(c in ALLOWED_SYMBOLS for c in tokens[0]):
        tokens = list(tokens[0])
    return tokens


def _looks_like_grid_row(line):
    """True for a line made only of valid symbols, with an optional leading integer row index."""
    tokens = _row_tokens(line)
    if len(tokens) >= 2 and tokens[0].isdigit():
        tokens = tokens[1:]
    return bool(tokens) and all(t in ALLOWED_SYMBOLS for t in tokens)


def _is_grid_header(line):
    """Header lines such as 'Row / Col 0 1 2 3' or '0 1 2 3 4 5 6 7' carry no cells and are skipped."""
    low = line.lower()
    if low.startswith("row") and "col" in low:
        return True
    tokens = [t for t in re.split(r"[\s,]+", line) if t]
    return bool(tokens) and all(t.isdigit() for t in tokens) and len(tokens) > 2


def parse_input(text):
    """Read the input text. Returns a dict with the grid, start, survivors and any messages.

    Fatal problems (no grid, bad rows, bad start) are listed under 'fatal'. Problems with one
    survivor are listed under 'skipped' and that survivor is dropped. Nothing is hard-coded: sizes,
    survivors, capacity and costs all come from the text.
    """
    data = {"rows": None, "cols": None, "grid_lines": [], "start": None, "survivors": [],
            "survivors_given": False, "capacity": None, "costs": dict(DEFAULT_COSTS),
            "fatal": [], "skipped": [], "notes": []}
    section = None
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z]+)\s*:\s*(.*)$", line)
        if m and m.group(1).lower() in KEYS:
            key, value = m.group(1).lower(), m.group(2).strip()
            section = key
            if key in ("rows", "cols", "columns", "capacity"):
                try:
                    number_value = int(value)
                except ValueError:
                    data["fatal"].append(f"line {number}: '{key}' needs an integer, got '{value}'")
                    continue
                if key == "rows":
                    data["rows"] = number_value
                elif key == "capacity":
                    if number_value < 1:
                        data["fatal"].append(f"line {number}: capacity must be at least 1")
                    data["capacity"] = number_value
                else:
                    data["cols"] = number_value
            elif key == "start":
                pts = _pairs(value)
                if len(pts) != 1:
                    data["fatal"].append(f"line {number}: 'start' needs exactly one (x,y) pair")
                else:
                    data["start"] = pts[0]
            elif key in ("survivor", "survivors"):
                data["survivors_given"] = True
                data["survivors"].extend(_pairs(value))
                if not _pairs(value) and value:
                    data["skipped"].append(f"line {number}: no (x,y) pair found in '{value}'")
            elif key == "costs":
                tokens = re.split(r"[\s,]+", value.strip())
                if len(tokens) % 2:
                    data["fatal"].append(f"line {number}: 'costs' needs symbol value pairs")
                for sym, val in zip(tokens[::2], tokens[1::2]):
                    if sym not in ALLOWED_SYMBOLS:
                        data["fatal"].append(f"line {number}: unknown symbol '{sym}' in costs")
                        continue
                    try:
                        data["costs"][sym] = math.inf if val.lower() in ("inf", "infinity") else float(val)
                    except ValueError:
                        data["fatal"].append(f"line {number}: cost '{val}' is not a number")
            continue

        if section in (None, "rows", "cols", "columns") and _is_grid_header(line):
            continue                              # column-number header such as "Row / Col 0 1 2 3"
        if section in (None, "rows", "cols", "columns") and _looks_like_grid_row(line):
            section = "grid"                      # plain grid rows without a 'grid:' line
            data["notes"].append(f"line {number}: grid rows recognised without a 'grid:' line")
        if section == "grid":
            if _is_grid_header(line):
                continue
            data["grid_lines"].append((number, _row_tokens(line)))
        else:
            data["fatal"].append(f"line {number}: unexpected text '{line}' "
                                 f"(expected a key such as rows:, grid:, start:, survivors:)")

    _build_grid(data)
    return data


def _build_grid(data):
    """Turn the grid lines into a rectangular list of symbols and resolve start and survivors."""
    if not data["grid_lines"]:
        data["fatal"].append("no grid found: add a 'grid:' section")
        return
    # costs must be positive: A* and the h1 optimality argument need every step to cost at least 1
    for sym, value in data["costs"].items():
        if math.isnan(value) or value <= 0:
            data["fatal"].append(f"cost of '{sym}' must be positive, got {value}")
        elif not math.isinf(value) and value < 1:
            data["notes"].append(f"cost of '{sym}' is {value:g}, below 1: h1 may overestimate, "
                                 f"so A* optimality is not guaranteed")

    # row index labels written as a first token ("0 S . . F"): drop them when every row has one
    rows_tokens = [t for _, t in data["grid_lines"]]
    if rows_tokens and all(len(t) >= 2 and t[0].isdigit() and all(s in ALLOWED_SYMBOLS for s in t[1:])
                           for t in rows_tokens):
        data["grid_lines"] = [(n, t[1:]) for n, t in data["grid_lines"]]
        data["notes"].append("row index labels at the start of each grid row were ignored")

    width = len(data["grid_lines"][0][1])
    cells = []
    for number, tokens in data["grid_lines"]:
        if len(tokens) != width:
            data["fatal"].append(f"line {number}: row has {len(tokens)} cells, expected {width} (ragged grid)")
        for t in tokens:
            if t not in ALLOWED_SYMBOLS:
                data["fatal"].append(f"line {number}: unknown symbol '{t}' (allowed: {' '.join(sorted(ALLOWED_SYMBOLS))})")
        cells.append(tokens)
    n_rows, n_cols = len(cells), width
    if data["rows"] is not None and data["rows"] != n_rows:
        data["fatal"].append(f"rows: {data['rows']} does not match the {n_rows} grid rows given")
    if data["cols"] is not None and data["cols"] != n_cols:
        data["fatal"].append(f"cols: {data['cols']} does not match the {n_cols} grid columns given")
    data["cells"] = cells
    data["n_rows"], data["n_cols"] = n_rows, n_cols
    if data["capacity"] is None:
        data["capacity"] = n_rows * n_cols
        data["notes"].append(f"capacity not given: using rows x cols = {data['capacity']}")

    grid_starts = [(x, y) for y, row in enumerate(cells) for x, s in enumerate(row) if s == "S"]
    grid_survivors = [(x, y) for y, row in enumerate(cells) for x, s in enumerate(row) if s == "E"]
    if data["start"] is None:
        if len(grid_starts) != 1:
            data["fatal"].append(f"need exactly one start: found {len(grid_starts)} 'S' cells and no start: line")
        else:
            data["start"] = grid_starts[0]
    elif grid_starts and grid_starts != [data["start"]]:
        data["fatal"].append(f"start {data['start']} conflicts with the S cell at {grid_starts}")

    if not data["survivors_given"]:
        data["survivors"] = grid_survivors
        if not grid_survivors:
            data["skipped"].append("no survivor given and no E cell in the grid")
        data["notes"].append(f"survivors taken from E cells in the grid: {grid_survivors}")

    def sym_at(x, y):
        """Symbol at (x, y), or None when outside a (possibly ragged) row. Never raises."""
        if 0 <= y < len(cells) and 0 <= x < len(cells[y]):
            return cells[y][x]
        return None

    if data["start"] is not None:
        sx, sy = data["start"]
        if sym_at(sx, sy) is None:
            data["fatal"].append(f"start {data['start']} is outside the {n_cols}x{n_rows} grid")
        elif sym_at(sx, sy) == "X":
            data["fatal"].append(f"start {data['start']} is on a collapsed cell (X)")

    clean = []
    for sx, sy in data["survivors"]:
        if sym_at(sx, sy) is None:
            data["skipped"].append(f"survivor ({sx},{sy}) is outside the grid; skipped")
        elif sym_at(sx, sy) == "X":
            data["skipped"].append(f"survivor ({sx},{sy}) is on a collapsed cell (X); skipped")
        elif (sx, sy) == data["start"]:
            data["skipped"].append(f"survivor ({sx},{sy}) is the start cell; skipped")
        elif (sx, sy) in clean:
            data["skipped"].append(f"survivor ({sx},{sy}) is listed twice; kept once")
        else:
            clean.append((sx, sy))
    data["survivors"] = clean
    if not clean and not data["fatal"]:
        data["skipped"].append("no valid survivor left to rescue")


# ---------------------------------------------------------------- 3. grid model
class Grid:
    """Rectangular grid. cells[y][x] holds the symbol; cost comes from the cost table."""

    def __init__(self, cells, costs):
        self.cells = [list(r) for r in cells]
        self.costs = costs
        self.rows = len(self.cells)
        self.cols = len(self.cells[0])

    def inside(self, x, y):
        return 0 <= x < self.cols and 0 <= y < self.rows

    def symbol(self, x, y):
        return self.cells[y][x]

    def cost(self, x, y):
        return self.costs[self.symbol(x, y)]

    def blocked(self, x, y):
        return math.isinf(self.cost(x, y))

    def neighbours(self, x, y):
        """Yields (direction_rank, name, nx, ny) in the required order E, N, W, S. Off-grid moves are skipped."""
        for rank, (name, dx, dy) in enumerate(DIRECTIONS):
            nx, ny = x + dx, y + dy
            if self.inside(nx, ny):
                yield rank, name, nx, ny

    def hazard(self, x, y):
        return HAZARD_SYMBOLS.get(self.symbol(x, y))


# ------------------------------------------------------ 4. bounded data structures
class StructureFullError(Exception):
    """Raised when an insert is attempted on a full OPEN or CLOSED structure."""


class StructureEmptyError(Exception):
    """Raised when a remove is attempted on an empty OPEN structure."""


class BoundedPriorityQueue:
    """OPEN list: a min-heap ordered by (key, direction rank, insertion order), with a fixed capacity.

    Lazy deletion is used for updates: a stale heap entry is skipped when popped. The live size
    (len) is what counts against the capacity and what the memory metric reports.
    """

    def __init__(self, name, capacity):
        self.name = name
        self.capacity = capacity
        self._heap = []
        self._live = {}          # node -> (key, rank, seq) of its current entry
        self._seq = 0

    def __len__(self):
        return len(self._live)

    def __contains__(self, node):
        return node in self._live

    def key_of(self, node):
        return self._live[node][0]

    def push_or_update(self, node, key, rank):
        """Insert node, or lower its key if it is already present. Raises StructureFullError when full."""
        if node in self._live:
            if key < self._live[node][0]:
                self._add_entry(node, key, rank)
                return "updated"
            return "kept"
        if len(self._live) >= self.capacity:
            raise StructureFullError(f"{self.name} is full (capacity {self.capacity}); cannot insert {node}")
        self._add_entry(node, key, rank)
        return "inserted"

    def _add_entry(self, node, key, rank):
        self._seq += 1
        self._live[node] = (key, rank, self._seq)
        heapq.heappush(self._heap, (key, rank, self._seq, node))

    def pop(self):
        """Remove and return (node, key) with the lowest key. Raises StructureEmptyError when empty."""
        while self._heap:
            key, rank, seq, node = heapq.heappop(self._heap)
            live = self._live.get(node)
            if live is not None and live[2] == seq:
                del self._live[node]
                return node, key
        raise StructureEmptyError(f"{self.name} is empty; nothing to remove")

    def peek(self):
        """Lowest live entry without removing it, or None. Stale heap entries at the top are discarded."""
        while self._heap:
            key, rank, seq, node = self._heap[0]
            live = self._live.get(node)
            if live is not None and live[2] == seq:
                return node, key
            heapq.heappop(self._heap)
        return None

    def snapshot(self):
        """Live entries sorted by priority, as (node, key) pairs (for logs)."""
        out = []
        for node, (key, rank, seq) in self._live.items():
            out.append((key, rank, seq, node))
        return [(node, key) for key, rank, seq, node in sorted(out)]


class BoundedSet:
    """CLOSED list with a fixed capacity. Adding a node twice is harmless."""

    def __init__(self, name, capacity):
        self.name = name
        self.capacity = capacity
        self._items = []
        self._set = set()

    def __len__(self):
        return len(self._items)

    def __contains__(self, node):
        return node in self._set

    def add(self, node):
        if node in self._set:
            return
        if len(self._items) >= self.capacity:
            raise StructureFullError(f"{self.name} is full (capacity {self.capacity}); cannot add {node}")
        self._items.append(node)
        self._set.add(node)

    def snapshot(self):
        return list(self._items)


# ---------------------------------------------------------------- 5. heuristics
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def h1(grid, node, goal):
    """h1 = |xn - xg| + |yn - yg|."""
    return manhattan(node, goal)


def h2(grid, node, goal):
    """h2 = D(n,g) x Ravg(n,g).

    D = Manhattan distance to the goal. Ravg = mean transition cost of the non-collapsed cells in the
    rectangle spanned by the current cell and the goal (both corners included). Collapsed cells are
    excluded from the mean; if the rectangle has no traversable cell, h2 is infinity.
    Assumption stated in the report: Ci is the transition cost (1, 5 or 7) of each cell.
    """
    x0, x1 = sorted((node[0], goal[0]))
    y0, y1 = sorted((node[1], goal[1]))
    costs = [grid.cost(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1) if not grid.blocked(x, y)]
    if not costs:
        return math.inf
    return manhattan(node, goal) * (sum(costs) / len(costs))


HEURISTICS = {"h1": h1, "h2": h2}


# --------------------------------------------------------------- 6. search
DEFINITION_LINES = [
    "nodes expanded  = nodes moved from OPEN to CLOSED, including the goal node (goal test on removal)",
    "nodes generated = nodes inserted into OPEN, including the start node",
    "memory          = maximum of |OPEN| + |CLOSED|, sampled after every expansion",
    "path cost       = sum of the transition costs of the cells entered (the start cell is not counted)",
    "path length     = number of moves",
    "hazard cells    = fire (F) and gas (G) cells entered on the route",
    "risk cost       = sum of the transition costs of the hazard cells entered (F = 7, G = 5)",
    "risk penalty    = sum of (cost - 1) over the cells entered (the extra cost caused by hazards)",
    "off-route       = expanded nodes that are not on the final route (exploration that did not help)",
    "optimal         = path cost equals the Dijkstra reference cost (a check only, not a required algorithm)",
]


class SearchLog:
    """Collects one record per iteration (expansion) and any structure messages."""

    def __init__(self):
        self.iterations = []
        self.messages = []

    def add(self, record):
        self.iterations.append(record)

    def message(self, text):
        self.messages.append(text)


def _fmt(v):
    return "inf" if v == math.inf else (f"{v:g}" if isinstance(v, float) else str(v))


def _route(parent, goal):
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = parent[node]
    return list(reversed(path))


def _note(record, cell, move, status, h=None):
    """Adds one neighbour line to the iteration record (does nothing when logging is off)."""
    if record is not None:
        record["neighbours"].append({"cell": cell, "move": move, "status": status, "h": h})


def _tie_text(snapshot):
    """Explains a tie among the lowest-key OPEN nodes (snapshot is sorted by key, then direction)."""
    if not snapshot:
        return None
    best = snapshot[0][1]
    tied = [n for n, k in snapshot if k == best]
    if len(tied) > 1:
        return (f"{len(tied)} nodes tie at {_fmt(best)} {tied}: broken by the direction that generated "
                f"them, East > North > West > South, then by insertion order")
    return None


def _finish_record(record, open_q, closed, key_name, goal_reached=False):
    """Fills in OPEN and CLOSED after the expansion, the selected next location and the reason."""
    record["open_after"] = open_q.snapshot()
    record["closed_after"] = closed.snapshot()
    if goal_reached:
        record["selected"] = None
        record["reason"] = "the goal was removed from OPEN: the survivor is reached and the search stops"
        return
    nxt = open_q.peek()
    record["selected"] = nxt[0] if nxt else None
    if nxt is None:
        record["reason"] = "OPEN is empty: no path to the survivor"
        return
    text = f"lowest {key_name} in OPEN is {_fmt(nxt[1])} at {nxt[0]}"
    tie = _tie_text(record["open_after"])
    record["reason"] = text + ("; " + tie if tie else "")


def _base_result(name, heur_name, start, goal, expanded, generated, peak, t0, log):
    return {"algorithm": name, "heuristic": heur_name, "start": start, "goal": goal,
            "expanded": expanded, "generated": generated, "peak_memory": peak,
            "time_ms": (time.perf_counter() - t0) * 1000.0,
            "iterations": log.iterations, "messages": log.messages}


def _fail_result(name, heur_name, start, goal, expanded, generated, peak, t0, log, reason):
    res = _base_result(name, heur_name, start, goal, expanded, generated, peak, t0, log)
    res.update({"found": False, "route": [], "path_cost": None, "length": None, "fire": 0, "gas": 0,
                "hazard_cost": 0, "risk_penalty": 0, "final_h": None, "off_route": expanded,
                "off_route_ratio": 1.0 if expanded else 0.0, "reason": reason})
    return res


def _result(name, heur_name, grid, start, goal, route, expanded, generated, peak, t0, log):
    """Metrics for a successful search. Path cost is the sum of transition costs of the cells entered."""
    entered = route[1:]
    fire = sum(1 for x, y in entered if grid.hazard(x, y) == "fire")
    gas = sum(1 for x, y in entered if grid.hazard(x, y) == "gas")
    res = _base_result(name, heur_name, start, goal, expanded, generated, peak, t0, log)
    res.update({"found": True, "route": route, "path_cost": sum(grid.cost(x, y) for x, y in entered),
                "length": len(route) - 1, "fire": fire, "gas": gas,
                "hazard_cost": sum(grid.cost(x, y) for x, y in entered if grid.hazard(x, y)),
                "risk_penalty": sum(grid.cost(x, y) - 1 for x, y in entered),
                "final_h": HEURISTICS[heur_name](grid, goal, goal),
                "off_route": expanded - len(route),
                "off_route_ratio": (expanded - len(route)) / expanded if expanded else 0.0,
                "reason": "survivor reached"})
    return res


def gbfs(grid, start, goal, heur_name, cap_open, cap_closed, trace=True):
    """Greedy Best-First Search: always expands the OPEN node with the lowest h. A node in CLOSED is
    never revisited. With trace=False the per-iteration log is skipped (used for timing)."""
    heur = HEURISTICS[heur_name]
    name = f"GBFS-{heur_name}"
    log = SearchLog()
    open_q = BoundedPriorityQueue("OPEN", cap_open)
    closed = BoundedSet("CLOSED", cap_closed)
    parent = {start: None}
    generated, expanded, peak = 1, 0, 1       # the start node counts as generated
    t0 = time.perf_counter()
    try:
        open_q.push_or_update(start, heur(grid, start, goal), -1)
        while len(open_q) > 0:
            open_before = open_q.snapshot() if trace else None
            closed_before = closed.snapshot() if trace else None
            node, key = open_q.pop()
            closed.add(node)
            expanded += 1
            record = ({"iter": expanded, "current": node, "current_h": key, "open_before": open_before,
                       "closed_before": closed_before, "neighbours": []} if trace else None)
            if node == goal:
                peak = max(peak, len(open_q) + len(closed))
                if trace:
                    _finish_record(record, open_q, closed, "h", goal_reached=True)
                    log.add(record)
                return _result(name, heur_name, grid, start, goal, _route(parent, goal), expanded, generated,
                               peak, t0, log)
            for rank, dname, nx, ny in grid.neighbours(*node):
                nb = (nx, ny)
                if grid.blocked(nx, ny):
                    _note(record, nb, dname, "blocked (X)")
                elif nb in closed:
                    _note(record, nb, dname, "already in CLOSED")
                elif nb in open_q:
                    _note(record, nb, dname, "already in OPEN", open_q.key_of(nb))
                else:
                    hv = heur(grid, nb, goal)
                    open_q.push_or_update(nb, hv, rank)
                    parent[nb] = node
                    generated += 1
                    _note(record, nb, dname, "added to OPEN", hv)
            peak = max(peak, len(open_q) + len(closed))
            if trace:
                _finish_record(record, open_q, closed, "h")
                log.add(record)
        return _fail_result(name, heur_name, start, goal, expanded, generated, peak, t0, log,
                            "OPEN exhausted: survivor unreachable")
    except (StructureFullError, StructureEmptyError) as exc:
        log.message(f"structure error: {exc}")
        return _fail_result(name, heur_name, start, goal, expanded, generated, peak, t0, log, str(exc))


def astar(grid, start, goal, heur_name, cap_open, cap_closed, trace=True):
    """A*: expands the OPEN node with the lowest f = g + h, where g is the accumulated transition cost.
    With a consistent heuristic (h1 when every cost is at least 1) a CLOSED node is never reopened."""
    heur = HEURISTICS[heur_name]
    name = f"A*-{heur_name}"
    log = SearchLog()
    open_q = BoundedPriorityQueue("OPEN", cap_open)
    closed = BoundedSet("CLOSED", cap_closed)
    g = {start: 0}
    parent = {start: None}
    generated, expanded, peak = 1, 0, 1
    t0 = time.perf_counter()
    try:
        open_q.push_or_update(start, heur(grid, start, goal), -1)
        while len(open_q) > 0:
            open_before = open_q.snapshot() if trace else None
            closed_before = closed.snapshot() if trace else None
            node, f = open_q.pop()
            closed.add(node)
            expanded += 1
            record = ({"iter": expanded, "current": node, "current_f": f, "g": g[node],
                       "open_before": open_before, "closed_before": closed_before, "neighbours": []}
                      if trace else None)
            if node == goal:
                peak = max(peak, len(open_q) + len(closed))
                if trace:
                    _finish_record(record, open_q, closed, "f", goal_reached=True)
                    log.add(record)
                return _result(name, heur_name, grid, start, goal, _route(parent, goal), expanded, generated,
                               peak, t0, log)
            for rank, dname, nx, ny in grid.neighbours(*node):
                nb = (nx, ny)
                if grid.blocked(nx, ny):
                    _note(record, nb, dname, "blocked (X)")
                    continue
                if nb in closed:
                    _note(record, nb, dname, "already in CLOSED")
                    continue
                ng = g[node] + grid.cost(nx, ny)
                if nb in g and ng >= g[nb]:
                    _note(record, nb, dname, f"not better (g={_fmt(g[nb])} <= {_fmt(ng)})")
                    continue
                hv = heur(grid, nb, goal)
                g[nb] = ng
                parent[nb] = node
                status = open_q.push_or_update(nb, ng + hv, rank)
                if status == "inserted":
                    generated += 1
                what = "added" if status == "inserted" else "cheaper path found, updated"
                _note(record, nb, dname, f"{what} (g={_fmt(ng)}, f={_fmt(ng + hv)})", hv)
            peak = max(peak, len(open_q) + len(closed))
            if trace:
                _finish_record(record, open_q, closed, "f")
                log.add(record)
        return _fail_result(name, heur_name, start, goal, expanded, generated, peak, t0, log,
                            "OPEN exhausted: survivor unreachable")
    except (StructureFullError, StructureEmptyError) as exc:
        log.message(f"structure error: {exc}")
        return _fail_result(name, heur_name, start, goal, expanded, generated, peak, t0, log, str(exc))


def run_search(kind, heur_name, grid, start, goal, cap_open, cap_closed, trace=True):
    if kind == "gbfs":
        return gbfs(grid, start, goal, heur_name, cap_open, cap_closed, trace)
    return astar(grid, start, goal, heur_name, cap_open, cap_closed, trace)


def dijkstra_cost(grid, start, goal):
    """Reference optimum: the least total transition cost from start to goal, or None if unreachable.
    Used only to judge completeness and optimality; it is not one of the assignment's algorithms."""
    best = {start: 0}
    heap = [(0, start)]
    while heap:
        d, node = heapq.heappop(heap)
        if node == goal:
            return d
        if d > best.get(node, math.inf):
            continue
        for _, _, nx, ny in grid.neighbours(*node):
            if grid.blocked(nx, ny):
                continue
            nd = d + grid.cost(nx, ny)
            if nd < best.get((nx, ny), math.inf):
                best[(nx, ny)] = nd
                heapq.heappush(heap, (nd, (nx, ny)))
    return None


def measure_time(kind, heur_name, grid, start, goal, cap_open, cap_closed, repeats):
    """Median search time in ms over `repeats` runs with logging off. The same method is used for every
    algorithm, so the times are comparable (a single run is dominated by timer noise on a small grid)."""
    runs = [run_search(kind, heur_name, grid, start, goal, cap_open, cap_closed, trace=False)["time_ms"]
            for _ in range(max(1, repeats))]
    return statistics.median(runs)


# ------------------------------------------- 7. metrics, drawing and images
def render_grid(grid, route=(), explored=(), frontier=(), robot=None, survivors=(), start=None, legend=True):
    """Text picture of the grid. R robot, S start, E survivor, + final route, * explored (CLOSED),
    o frontier (OPEN), . safe, G gas, F fire, X collapsed. Route and explored cells use different marks."""
    route_set, explored_set, frontier_set = set(route), set(explored), set(frontier)
    survivors = set(survivors)
    lines = ["    " + " ".join(f"{x}" for x in range(grid.cols)) + "   (x = column)"]
    for y in range(grid.rows):
        cells = []
        for x in range(grid.cols):
            sym = grid.symbol(x, y)
            here = (x, y)
            if robot == here:
                sym = "R"
            elif here in survivors and sym != "X":
                sym = "E"
            elif start == here and sym != "X":
                sym = "S"
            elif here in route_set:
                sym = "+"
            elif here in explored_set and sym in (".", "G", "F"):
                sym = "*"
            elif here in frontier_set and sym in (".", "G", "F"):
                sym = "o"
            cells.append(sym)
        lines.append(f"{y:>3} " + " ".join(cells))
    if legend:
        lines.append("Legend: R robot, S start, E survivor, . safe (1), G gas (5), F fire (7), X collapsed (blocked), "
                     "+ final route, * explored (CLOSED), o frontier (OPEN)")
    return "\n".join(lines)


def initial_grid_text(grid, survivors, start):
    return render_grid(grid, robot=start, survivors=survivors) + (
        f"\nRescue robot R is deployed at {start}; survivors: {survivors}; grid {grid.cols} x {grid.rows}")


ANSI_CODES = {"X": "40;97", "G": "43;30", "F": "41;97", ".": "47;30", "S": "42;30", "E": "45;97", "R": "44;97"}


def ansi_grid(grid, start, survivors):
    """Coloured picture for a terminal (robot blue, survivor magenta, corridor white, gas yellow,
    fire red, collapsed black). Only printed when the output is a terminal."""
    lines = []
    for y in range(grid.rows):
        cells = []
        for x in range(grid.cols):
            sym = grid.symbol(x, y)
            if (x, y) == start:
                sym = "R"
            elif (x, y) in survivors and sym != "X":
                sym = "E"
            cells.append(f"\033[{ANSI_CODES.get(sym, '0')}m {sym} \033[0m")
        lines.append("".join(cells))
    return "\n".join(lines)


def format_iteration(rec, kind, grid, start, goal):
    """One iteration as the assignment lists it: location, OPEN, CLOSED, neighbours, heuristic values,
    selected next location, reason and the updated environment grid."""
    lines = [f"--- Iteration {rec['iter']} ---"]
    lines.append(f"1. Current robot location (node expanded): {rec['current']}")
    if kind == "gbfs":
        lines.append(f"   key h(current) = {_fmt(rec['current_h'])}")
    else:
        lines.append(f"   g = {_fmt(rec['g'])}, f = g + h = {_fmt(rec['current_f'])}")
    before = ", ".join(f"{n} [{_fmt(k)}]" for n, k in rec["open_before"]) or "(empty)"
    after = ", ".join(f"{n} [{_fmt(k)}]" for n, k in rec["open_after"]) or "(empty)"
    closed = ", ".join(str(c) for c in rec["closed_after"]) or "(empty)"
    lines.append(f"2. OPEN list before the selection (sorted by key): {before}")
    lines.append(f"   OPEN list after expanding {rec['current']}: {after}")
    lines.append(f"3. CLOSED list (explored, including {rec['current']}): {closed}")
    if rec["neighbours"]:
        lines.append("4. Available neighbouring locations (order E, N, W, S):")
        for nb in rec["neighbours"]:
            hv = "" if nb["h"] is None else f", h = {_fmt(nb['h'])}"
            lines.append(f"     {nb['move']:<5} {nb['cell']}: {nb['status']}{hv}")
    else:
        lines.append("4. Available neighbouring locations: none")
    values = ", ".join(f"{nb['cell']}={_fmt(nb['h'])}" for nb in rec["neighbours"] if nb["h"] is not None)
    lines.append("5. Calculated heuristic values: " + (values or "none calculated"))
    lines.append(f"6. Selected next location: {rec.get('selected')}")
    lines.append(f"7. Reason: {rec.get('reason', '')}")
    lines.append("8. Updated environment grid:")
    lines.append(render_grid(grid, explored=rec["closed_after"], frontier=[n for n, _ in rec["open_after"]],
                             robot=rec["current"], survivors=[goal], start=start, legend=False))
    return "\n".join(lines)


def _mpl():
    """pyplot with a file-only backend, or None when matplotlib is not installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


PALETTE = {".": "#ffffff", "S": "#d4f1d4", "E": "#ffd6d6", "G": "#ffe08a", "F": "#ffa94d", "X": "#4a4a4a"}


def _draw_cells(ax, grid):
    from matplotlib.patches import Rectangle
    for y in range(grid.rows):
        for x in range(grid.cols):
            sym = grid.symbol(x, y)
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=PALETTE.get(sym, "#ffffff"), edgecolor="#888888"))
            if sym in ("G", "F"):
                ax.text(x + 0.5, y + 0.5, sym, ha="center", va="center", fontsize=8, zorder=6)
            elif sym == "X":
                ax.text(x + 0.5, y + 0.5, "X", ha="center", va="center", fontsize=8, color="white", zorder=6)
    ax.set_xlim(0, grid.cols)
    ax.set_ylim(grid.rows, 0)
    ax.set_aspect("equal")
    ax.set_xticks([i + 0.5 for i in range(grid.cols)])
    ax.set_xticklabels(range(grid.cols), fontsize=7)
    ax.set_yticks([i + 0.5 for i in range(grid.rows)])
    ax.set_yticklabels(range(grid.rows), fontsize=7)
    ax.set_xlabel("x (column)", fontsize=8)
    ax.set_ylabel("y (row)", fontsize=8)


def _draw_agents(ax, start, survivors):
    from matplotlib.patches import Circle
    ax.add_patch(Circle((start[0] + 0.5, start[1] + 0.5), 0.33, facecolor="#1f77b4", edgecolor="black", zorder=4))
    ax.text(start[0] + 0.5, start[1] + 0.5, "R", ha="center", va="center", color="white", fontsize=8,
            fontweight="bold", zorder=7)
    for sx, sy in survivors:
        ax.add_patch(Circle((sx + 0.5, sy + 0.5), 0.33, facecolor="#d62728", edgecolor="black", zorder=4))
        ax.text(sx + 0.5, sy + 0.5, "E", ha="center", va="center", color="white", fontsize=8,
                fontweight="bold", zorder=7)


def _legend_handles(extra=()):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4", markersize=9,
                      label="Rescue robot (R)"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", markersize=9,
                      label="Survivor (E)"),
               Patch(facecolor=PALETTE["."], edgecolor="#888888", label="Safe corridor (1)"),
               Patch(facecolor=PALETTE["G"], edgecolor="#888888", label="Gas leakage (5)"),
               Patch(facecolor=PALETTE["F"], edgecolor="#888888", label="Fire (7)"),
               Patch(facecolor=PALETTE["X"], edgecolor="#888888", label="Collapsed (blocked)")]
    return handles + list(extra)


def environment_image(grid, start, survivors, out_path):
    """Colour picture of the initial environment with icons for robot and survivor and a legend."""
    plt = _mpl()
    if plt is None:
        return None
    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    _draw_cells(ax, grid)
    _draw_agents(ax, start, survivors)
    ax.set_title("Initial environment", fontsize=10)
    ax.legend(handles=_legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=7,
              frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def route_image(grid, res, explored, out_path):
    """Final route (thick line) over the explored nodes (light blue) and blocked cells (dark grey)."""
    plt = _mpl()
    if plt is None or not res["found"]:
        return None
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    _draw_cells(ax, grid)
    on_route = set(res["route"])
    for x, y in explored:
        if (x, y) not in on_route and not grid.blocked(x, y):
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor="#9ecae1", alpha=0.6, edgecolor="none"))
    ax.plot([c[0] + 0.5 for c in res["route"]], [c[1] + 0.5 for c in res["route"]], "-o", color="#08306b",
            linewidth=3, markersize=4, zorder=3)
    _draw_agents(ax, res["start"], [res["goal"]])
    ax.set_title(f"{res['algorithm']}: route to survivor {res['goal']} - steps {res['length']}, "
                 f"cost {res['path_cost']}, hazards {res['fire'] + res['gas']}", fontsize=8)
    extra = [Line2D([0], [0], color="#08306b", linewidth=3, label="Final route"),
             Patch(facecolor="#9ecae1", alpha=0.6, label="Explored (CLOSED), not on route")]
    ax.legend(handles=_legend_handles(extra), loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3,
              fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def heatmap_images(grid, goal, out_dir):
    """Heatmaps of h1 and h2 over the grid (collapsed cells in grey). Returns the file names."""
    plt = _mpl()
    if plt is None:
        return []
    import numpy as np
    files = []
    for name in ("h1", "h2"):
        values = np.full((grid.rows, grid.cols), np.nan)
        for y in range(grid.rows):
            for x in range(grid.cols):
                if not grid.blocked(x, y):
                    values[y, x] = HEURISTICS[name](grid, (x, y), goal)
        fig, ax = plt.subplots(figsize=(6, 5))
        cmap = plt.get_cmap("YlOrRd").copy()
        cmap.set_bad("#9e9e9e")
        image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap)
        for y in range(grid.rows):
            for x in range(grid.cols):
                if not np.isnan(values[y, x]):
                    ax.text(x, y, f"{values[y, x]:.1f}", ha="center", va="center", fontsize=7)
                else:
                    ax.text(x, y, "X", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(grid.cols))
        ax.set_yticks(range(grid.rows))
        ax.set_title(f"Heuristic {name} to survivor {goal}")
        ax.set_xlabel("x (column)")
        ax.set_ylabel("y (row)")
        fig.colorbar(image, ax=ax)
        fname = os.path.join(out_dir, f"heatmap_{name}_survivor_{goal[0]}_{goal[1]}.png")
        fig.tight_layout()
        fig.savefig(fname, dpi=110)
        plt.close(fig)
        files.append(fname)
    return files


# ---------------------------------------------------- 8. rescue sequence and reports
def nearest_first(position, survivors):
    """Survivor with the lowest h1 from the robot's position; ties by column then row."""
    return min(survivors, key=lambda s: (manhattan(position, s), s[0], s[1]))


def rescue_sequence(kind, heur_name, grid, start, survivors, cap_open, cap_closed, repeats=1):
    """Serve each survivor in nearest-first order. The robot moves to a survivor once it is reached.

    Each result carries the iteration log (one traced run), a median time over `repeats` untraced runs,
    and the Dijkstra reference used to judge completeness and optimality."""
    position = start
    remaining = list(survivors)
    results = []
    while remaining:
        target = nearest_first(position, remaining)
        remaining.remove(target)
        res = run_search(kind, heur_name, grid, position, target, cap_open, cap_closed, trace=True)
        res["order"] = len(results) + 1
        res["time_ms"] = measure_time(kind, heur_name, grid, position, target, cap_open, cap_closed, repeats)
        optimum = dijkstra_cost(grid, position, target)
        res["optimal_cost"] = optimum
        res["reachable"] = optimum is not None
        res["complete_ok"] = res["found"] == res["reachable"]
        res["optimal"] = bool(res["found"] and optimum is not None and abs(res["path_cost"] - optimum) < 1e-9)
        results.append(res)
        if res["found"]:
            position = target
    return results


def answers(first_results):
    """Answers to the four questions in the assignment, from the measured Test Case 1 numbers."""
    by = {r["algorithm"]: r for r in first_results}
    out = []
    g1, g2, a = by.get("GBFS-h1"), by.get("GBFS-h2"), by.get("A*-h1")
    if g1 and g2 and g1["found"] and g2["found"]:
        verdict = "yes" if g1["length"] < g2["length"] else ("same" if g1["length"] == g2["length"] else "no")
        out.append(f"Q1. Does GBFS-h1 select a shorter route than GBFS-h2? {verdict} "
                   f"(steps: h1 = {g1['length']}, h2 = {g2['length']}; path cost: h1 = {g1['path_cost']}, "
                   f"h2 = {g2['path_cost']}).")
        h_1, h_2 = g1["fire"] + g1["gas"], g2["fire"] + g2["gas"]
        verdict = "yes" if h_2 < h_1 else ("same" if h_2 == h_1 else "no")
        out.append(f"Q2. Does h2 reduce the number of hazardous cells entered? {verdict} "
                   f"(hazards: h1 = {h_1}, h2 = {h_2}).")
    if a and a["found"] and g1 and g2 and g1["found"] and g2["found"]:
        lower_than = [r["algorithm"] for r in (g1, g2) if a["path_cost"] < r["path_cost"]]
        equal_to = [r["algorithm"] for r in (g1, g2) if a["path_cost"] == r["path_cost"]]
        if len(lower_than) == 2:
            verdict = "yes, strictly lower than both"
        else:
            verdict = (f"no, it is lower than {', '.join(lower_than) or 'none'}"
                       + (f" and equal to {', '.join(equal_to)}" if equal_to else ""))
        out.append(f"Q3. Does A*-h1 find a lower-cost route than both GBFS implementations? {verdict} "
                   f"(path cost: A* = {a['path_cost']}, GBFS-h1 = {g1['path_cost']}, GBFS-h2 = {g2['path_cost']}).")
    counted = [r for r in first_results if r["found"]] or first_results
    if counted:
        fewest_n = min(r["expanded"] for r in counted)
        leaders = [r["algorithm"] for r in counted if r["expanded"] == fewest_n]
        out.append(f"Q4. Which algorithm expands the fewest nodes? {' and '.join(leaders)} "
                   f"({fewest_n} expansions; "
                   + ", ".join(f"{r['algorithm']} = {r['expanded']}" for r in counted) + ").")
    return out


def metrics_table(results):
    """The seven metrics the assignment asks for, with its own names, identical for every algorithm."""
    head = (f"{'Algorithm':<9} {'Survivor':<9} {'Nodes Expanded':>14} {'Execution Time (ms)':>19} "
            f"{'Memory (OPEN+CLOSED)':>20} {'Path Cost':>9} {'Path Length':>11} {'Heuristic Value':>15} "
            f"{'Hazards fire/gas/total':>22}")
    rows = [head, "-" * len(head)]
    for r in results:
        cost = "-" if r["path_cost"] is None else str(r["path_cost"])
        length = "-" if r["length"] is None else str(r["length"])
        final_h = "-" if r["final_h"] is None else _fmt(r["final_h"])
        hazards = f"{r['fire']}/{r['gas']}/{r['fire'] + r['gas']}" if r["found"] else "-"
        rows.append(f"{r['algorithm']:<9} {str(r['goal']):<9} {r['expanded']:>14} {r['time_ms']:>19.4f} "
                    f"{r['peak_memory']:>20} {cost:>9} {length:>11} {final_h:>15} {hazards:>22}")
    return "\n".join(rows)


def quality_table(results):
    """Completeness, optimality, risk and exploration waste (judged against the Dijkstra reference)."""
    head = (f"{'Algorithm':<9} {'Survivor':<9} {'Found':>5} {'Reachable':>9} {'Complete':>8} {'Optimal cost':>12} "
            f"{'Path cost':>9} {'Optimal?':>8} {'Risk cost':>9} {'Risk penalty':>12} {'Generated':>9} "
            f"{'Off-route':>9} {'Off-route %':>11}")
    rows = [head, "-" * len(head)]
    for r in results:
        opt = "-" if r["optimal_cost"] is None else _fmt(r["optimal_cost"])
        cost = "-" if r["path_cost"] is None else str(r["path_cost"])
        rows.append(f"{r['algorithm']:<9} {str(r['goal']):<9} {('yes' if r['found'] else 'no'):>5} "
                    f"{('yes' if r['reachable'] else 'no'):>9} {('yes' if r['complete_ok'] else 'NO'):>8} "
                    f"{opt:>12} {cost:>9} {('yes' if r['optimal'] else 'no'):>8} {r['hazard_cost']:>9} "
                    f"{r['risk_penalty']:>12} {r['generated']:>9} {r['off_route']:>9} "
                    f"{100.0 * r['off_route_ratio']:>10.1f}%")
    return "\n".join(rows)


def route_text(res):
    if not res["found"]:
        return "no route"
    return " -> ".join(str(c) for c in res["route"])


def write_report(path_out, data, grid, sequences, first_results, heat_files, image_files, extra_notes, repeats):
    out = []
    out.append("PS04 - Disaster rescue robot: GBFS (h1, h2) and A* (h1)")
    out.append("Group G164, registration 2025ac0587")
    out.append(f"Input: start {data['start']}, survivors {data['survivors']}, capacity {data['capacity']}, "
               f"grid {grid.cols} x {grid.rows}")
    out.append("Costs: " + ", ".join(f"{k}={_fmt(v)}" for k, v in data["costs"].items()))
    for n in data["notes"]:
        out.append("Note: " + n)
    for s in data["skipped"]:
        out.append("Skipped: " + s)
    out.append("")
    out.append("Definitions used for every algorithm (so the evaluation is consistent):")
    out.extend("  " + line for line in DEFINITION_LINES)
    out.append(f"  execution time  = median of {repeats} runs with logging off")
    out.append("")
    out.append("== Initial environment ==")
    out.append(initial_grid_text(grid, data["survivors"], data["start"]))
    out.append("The grid is not modified by any search; every search starts from the initial grid.")
    out.append("")
    for name, results in sequences.items():
        kind = "gbfs" if "GBFS" in name else "astar"
        out.append(f"######## {name} ########")
        for res in results:
            out.append(f"== Survivor {res['goal']} (order {res['order']}) from {res['start']} ==")
            for msg in res["messages"]:
                out.append("MESSAGE: " + msg)
            for rec in res["iterations"]:
                out.append(format_iteration(rec, kind, grid, res["start"], res["goal"]))
                out.append("")
            if res["found"]:
                explored = res["iterations"][-1]["closed_after"] if res["iterations"] else []
                out.append(f"== Final route (steps {res['length']}) ==")
                out.append(route_text(res))
                out.append(render_grid(grid, route=res["route"], explored=explored, survivors=[res["goal"]],
                                       start=res["start"]))
                out.append(f"Steps taken: {res['length']}; fire regions encountered: {res['fire']}; "
                           f"gas regions encountered: {res['gas']}")
                out.append(f"Total accumulated environmental risk cost: {res['hazard_cost']} "
                           f"(risk penalty above safe cost: {res['risk_penalty']}); "
                           f"total path cost: {res['path_cost']}; final heuristic value: {_fmt(res['final_h'])}")
                out.append(f"Optimal cost (Dijkstra reference): {_fmt(res['optimal_cost'])}; "
                           f"this route is {'optimal' if res['optimal'] else 'NOT optimal'}")
            else:
                out.append(f"NOT FOUND: {res['reason']}. Nodes expanded: {res['expanded']}. "
                           f"Reference says the survivor is {'reachable' if res['reachable'] else 'unreachable'}.")
            out.append(f"Nodes expanded {res['expanded']}, generated {res['generated']}, "
                       f"peak OPEN+CLOSED {res['peak_memory']}, off-route expansions {res['off_route']}, "
                       f"median time {res['time_ms']:.4f} ms")
            out.append("")
    out.append("== Performance evaluation: the seven assignment metrics (Test Case 1 = first survivor) ==")
    out.append(metrics_table(first_results))
    out.append("")
    out.append("== Completeness, optimality, risk and exploration waste (Test Case 1) ==")
    out.append(quality_table(first_results))
    out.append("")
    out.append("== Answers to the guided questions (from the measured results) ==")
    out.extend(answers(first_results))
    out.append("")
    out.append("== All runs, nearest-first sequence per algorithm: the seven metrics ==")
    out.append(metrics_table([r for seq in sequences.values() for r in seq]))
    out.append("")
    out.append("== All runs: completeness, optimality, risk and exploration waste ==")
    out.append(quality_table([r for seq in sequences.values() for r in seq]))
    out.append("")
    if heat_files or image_files:
        out.append("Images written: " + ", ".join(os.path.basename(f) for f in list(image_files) + list(heat_files)))
    out.extend(extra_notes)
    with open(path_out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


# ------------------------------------------------ 10. alternative model (Model B)
class AdjacencyModel:
    """Model B: the same grid stored as an explicit adjacency list, built once before the search.

    It offers the same methods as Grid, so GBFS and A* run unchanged on either model. Model A (Grid)
    computes neighbours on demand; Model B reads them from a precomputed list. model_comparison_data
    measures what the precomputation costs and what it saves.
    """

    def __init__(self, grid):
        self._grid = grid
        self.rows, self.cols, self.costs = grid.rows, grid.cols, grid.costs
        self.adj = {(x, y): list(grid.neighbours(x, y)) for y in range(grid.rows) for x in range(grid.cols)}
        self.edge_count = sum(len(v) for v in self.adj.values())

    def inside(self, x, y):
        return self._grid.inside(x, y)

    def symbol(self, x, y):
        return self._grid.symbol(x, y)

    def cost(self, x, y):
        return self._grid.cost(x, y)

    def blocked(self, x, y):
        return self._grid.blocked(x, y)

    def hazard(self, x, y):
        return self._grid.hazard(x, y)

    def neighbours(self, x, y):
        return iter(self.adj[(x, y)])


def model_comparison_data(grid, start, goal, capacity, repeats):
    """Model A against Model B on the same searches: build cost, memory, time and equality of results."""
    import tracemalloc
    builds = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        model_b = AdjacencyModel(grid)
        builds.append((time.perf_counter() - t0) * 1000.0)
    tracemalloc.start()
    AdjacencyModel(grid)
    _, build_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rows = []
    for label, kind, hn in ALGORITHMS:
        a = run_search(kind, hn, grid, start, goal, capacity, capacity, trace=False)
        b = run_search(kind, hn, model_b, start, goal, capacity, capacity, trace=False)
        rows.append({"algorithm": label, "expanded": a["expanded"],
                     "time_a": measure_time(kind, hn, grid, start, goal, capacity, capacity, repeats),
                     "time_b": measure_time(kind, hn, model_b, start, goal, capacity, capacity, repeats),
                     "same": a["route"] == b["route"] and a["expanded"] == b["expanded"]})
    return {"edges": model_b.edge_count, "build_ms": statistics.median(builds), "build_kb": build_peak / 1024.0,
            "rows": rows}


def model_comparison_text(data):
    lines = [f"Model B build: {data['edges']} neighbour entries, median build {data['build_ms']:.4f} ms, "
             f"peak extra memory {data['build_kb']:.1f} KB",
             f"{'algorithm':<10} {'model':<8} {'expanded':>8} {'median ms':>10} {'same result':>12}"]
    for r in data["rows"]:
        lines.append(f"{r['algorithm']:<10} {'A grid':<8} {r['expanded']:>8} {r['time_a']:>10.4f} {str(r['same']):>12}")
        lines.append(f"{r['algorithm']:<10} {'B list':<8} {r['expanded']:>8} {r['time_b']:>10.4f} {str(r['same']):>12}")
    return "\n".join(lines)


# ------------------------------------------------ complexity experiments
EXPERIMENT_SIZES = (8, 16, 32)
EXPERIMENT_SEEDS = (1, 2, 3, 4, 5)
EXPERIMENT_MIX = {"X": 0.20, "G": 0.10, "F": 0.05}   # share of collapsed, gas and fire cells (rest is corridor)
EXPERIMENT_REPEATS = 3


def random_grid(n, seed):
    """Reproducible n x n grid: start (0,0), survivor (n-1,n-1), the rest drawn from EXPERIMENT_MIX."""
    import random
    rng = random.Random(seed)
    cells = []
    for _ in range(n):
        row = []
        for _ in range(n):
            r = rng.random()
            sym, acc = ".", 0.0
            for code, share in EXPERIMENT_MIX.items():
                acc += share
                if r < acc:
                    sym = code
                    break
            row.append(sym)
        cells.append(row)
    cells[0][0] = "S"
    cells[n - 1][n - 1] = "E"
    return cells


def _slope(xs, ys):
    """Least-squares slope of ys against xs."""
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else float("nan")


def run_experiments(out_dir):
    """Runs every algorithm on random grids of each size (logging off, median time) and writes the
    table, the fitted growth, completeness and optimality against Dijkstra, and a log-log plot."""
    import csv
    rows = []
    for n in EXPERIMENT_SIZES:
        for seed in EXPERIMENT_SEEDS:
            grid = Grid(random_grid(n, seed * 100 + n), DEFAULT_COSTS)
            optimum = dijkstra_cost(grid, (0, 0), (n - 1, n - 1))
            for label, kind, hn in ALGORITHMS:
                r = run_search(kind, hn, grid, (0, 0), (n - 1, n - 1), n * n, n * n, trace=False)
                t = measure_time(kind, hn, grid, (0, 0), (n - 1, n - 1), n * n, n * n, EXPERIMENT_REPEATS)
                rows.append({"size": n, "cells": n * n, "seed": seed, "algorithm": label,
                             "reachable": optimum is not None, "found": r["found"],
                             "optimal_cost": optimum, "path_cost": r["path_cost"],
                             "optimal": bool(r["found"] and optimum is not None
                                             and abs(r["path_cost"] - optimum) < 1e-9),
                             "expanded": r["expanded"], "generated": r["generated"],
                             "peak_memory": r["peak_memory"], "time_ms": round(t, 4), "steps": r["length"],
                             "off_route": r["off_route"]})
    with open(os.path.join(out_dir, "experiments_results.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def mean(key, data):
        return sum(float(r[key]) for r in data) / len(data) if data else float("nan")

    lines = ["Complexity experiments: random grids, seeds " + str(list(EXPERIMENT_SEEDS)) + ", sizes "
             + str(list(EXPERIMENT_SIZES)) + f", mix {EXPERIMENT_MIX}, capacity = cells, logging off, "
             f"median time of {EXPERIMENT_REPEATS} runs",
             f"{'algorithm':<10} {'size':>5} {'reachable':>9} {'found':>6} {'optimal':>8} {'expanded':>9} "
             f"{'generated':>10} {'peak':>7} {'time_ms':>9} {'steps':>7} {'cost/opt':>9}"]
    summary = {}
    for label, _, _ in ALGORITHMS:
        pts = []
        for n in EXPERIMENT_SIZES:
            sub = [r for r in rows if r["algorithm"] == label and r["size"] == n]
            found = [r for r in sub if r["found"]]
            reach = [r for r in sub if r["reachable"]]
            optimal = [r for r in found if r["optimal"]]
            ratios = [r["path_cost"] / r["optimal_cost"] for r in found if r["optimal_cost"]]
            expanded = mean("expanded", sub)
            summary[(label, n)] = expanded
            pts.append((n * n, expanded))
            lines.append(f"{label:<10} {n:>5} {f'{len(reach)}/{len(sub)}':>9} {f'{len(found)}/{len(sub)}':>6} "
                         f"{f'{len(optimal)}/{len(found)}':>8} {expanded:>9.1f} {mean('generated', sub):>10.1f} "
                         f"{mean('peak_memory', sub):>7.1f} {mean('time_ms', sub):>9.4f} "
                         f"{(mean('steps', found) if found else float('nan')):>7.1f} "
                         f"{(sum(ratios) / len(ratios) if ratios else float('nan')):>9.3f}")
        xs = [math.log(p[0]) for p in pts if p[1] > 0]
        ys = [math.log(p[1]) for p in pts if p[1] > 0]
        if len(xs) >= 2:
            lines.append(f"  {label}: expanded nodes grow about N^{_slope(xs, ys):.2f} "
                         f"(least-squares fit over {len(xs)} sizes; N = number of cells)")
    complete = sum(1 for r in rows if r["found"] == r["reachable"])
    lines.append(f"Completeness check: found == reachable in {complete} of {len(rows)} runs "
                 f"(an unreachable survivor is correctly reported as not found).")
    lines.append("Exploration waste (expanded nodes not on the final route, mean share over found runs):")
    for label, _, _ in ALGORITHMS:
        found = [r for r in rows if r["algorithm"] == label and r["found"] and r["expanded"]]
        if found:
            share = sum(r["off_route"] / r["expanded"] for r in found) / len(found)
            per_step = sum(r["expanded"] / r["steps"] for r in found if r["steps"]) / len(found)
            lines.append(f"  {label}: {100 * share:.1f}% off-route, {per_step:.2f} expansions per route step")

    plt = _mpl()
    if plt is not None:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for label, _, _ in ALGORITHMS:
            ax.plot([n * n for n in EXPERIMENT_SIZES], [summary[(label, n)] for n in EXPERIMENT_SIZES],
                    marker="o", label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("N = number of cells")
        ax.set_ylabel("mean nodes expanded")
        ax.set_title("Nodes expanded vs grid size (log-log)")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "complexity_loglog.png"), dpi=110)
        plt.close(fig)
        lines.append("Plot: complexity_loglog.png")
    else:
        lines.append("Plot skipped: matplotlib not installed")
    lines.append("Raw results: experiments_results.csv")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "experimentsPS04.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return text


# -------------------------------------------------------------- 9. self-tests
# Test data only (the sample from the assignment and a trap grid); the program itself reads its input.
SELFTEST_TC1 = ("rows: 8\ncols: 8\ngrid:\nS . . F . . . .\n. G . F . X . .\n. . . . . X G .\nX X . G . . . .\n"
                ". . . . X . . .\n. G . . . X . .\n. . X . . . . E\n. . . G . . X .\nsurvivors: (7,6)\n")
SELFTEST_TRAP = "grid:\nS . F . E\n. . . . .\n"


def run_self_tests(log_lines):
    """Boundary, error and correctness tests. Results are appended to log_lines; returns the failure count."""
    failures = 0

    def check(label, ok, detail=""):
        nonlocal failures
        if not ok:
            failures += 1
        log_lines.append(f"{'PASS' if ok else 'FAIL'}  {label} {detail}".rstrip())

    # --- data structures
    q = BoundedPriorityQueue("OPEN", 2)
    q.push_or_update("a", 1, 0)
    q.push_or_update("b", 2, 0)
    try:
        q.push_or_update("c", 3, 0)
        check("OPEN full raises", False)
    except StructureFullError as exc:
        check("OPEN full raises", True, f"({exc})")
    q.pop()
    q.pop()
    try:
        q.pop()
        check("OPEN empty raises", False)
    except StructureEmptyError as exc:
        check("OPEN empty raises", True, f"({exc})")
    s = BoundedSet("CLOSED", 1)
    s.add("x")
    try:
        s.add("y")
        check("CLOSED full raises", False)
    except StructureFullError as exc:
        check("CLOSED full raises", True, f"({exc})")
    q2 = BoundedPriorityQueue("OPEN", 5)
    q2.push_or_update("late", 1, 3)
    q2.push_or_update("early", 1, 0)
    check("equal keys leave in direction order (East before South)", q2.peek()[0] == "early")

    # --- parser: errors
    parsed = parse_input("rows: 2\ncols: 3\ngrid:\nS . X\n. G\nsurvivors: (2,1)\n")
    check("ragged grid reported", any("ragged" in m for m in parsed["fatal"]), str(parsed["fatal"]))
    parsed2 = parse_input("grid:\nS ? .\n. . E\n")
    check("unknown symbol reported", any("unknown symbol" in m for m in parsed2["fatal"]))
    parsed3 = parse_input("grid:\nS . X\n. . E\nsurvivors: (2,0)\n")
    check("survivor on X skipped", any("collapsed" in m for m in parsed3["skipped"])
          and parsed3["survivors"] == [], str(parsed3["skipped"]))
    parsed4 = parse_input("grid:\nS . .\n. . .\nsurvivors: (0,0) (9,9)\n")
    check("start equal to survivor and out-of-grid survivor skipped",
          parsed4["survivors"] == [] and any("start cell" in m for m in parsed4["skipped"])
          and any("outside the grid" in m for m in parsed4["skipped"]), str(parsed4["skipped"]))
    parsed5 = parse_input("grid:\nS . E\ncosts: G 0\n")
    check("zero cost rejected", any("must be positive" in m for m in parsed5["fatal"]), str(parsed5["fatal"]))
    parsed6 = parse_input("grid:\nS . E\ncosts: G 0.5\n")
    check("cost below 1 gives an optimality warning", any("below 1" in m for m in parsed6["notes"]))
    parsed7 = parse_input("grid:\nS . E\nstart: 5,5\n")
    check("start outside the grid reported", any("outside" in m for m in parsed7["fatal"]))

    # --- parser: tolerance for formats that were not specified
    plain = parse_input("S . . E\n. X . .\n")
    compact = parse_input("S..E\n.X..\n")
    labelled = parse_input("Row / Col 0 1 2 3\n0 S . . E\n1 . X . .\n")
    same = plain["cells"] == compact["cells"] == labelled["cells"] and not (
        plain["fatal"] or compact["fatal"] or labelled["fatal"])
    check("plain, compact and index-labelled grids give the same grid", same,
          str(plain["fatal"] + compact["fatal"] + labelled["fatal"]))

    # --- search behaviour
    p1 = parse_input(SELFTEST_TC1)
    grid1 = Grid(p1["cells"], p1["costs"])
    start1, goal1 = p1["start"], p1["survivors"][0]
    check("Test Case 1 start and survivor", start1 == (0, 0) and goal1 == (7, 6), f"({start1}, {goal1})")
    check("heuristic h1 at (0,0) to (7,6) = 13", h1(grid1, (0, 0), (7, 6)) == 13)
    check("heuristic h1 at goal = 0", h1(grid1, (7, 6), (7, 6)) == 0)
    expected_h2 = 13 * 88 / 56        # 56 traversable cells in the rectangle, total cost 88, distance 13
    check("heuristic h2 at (0,0) equals the hand value 13 x 88/56", abs(h2(grid1, (0, 0), (7, 6)) - expected_h2) < 1e-9,
          f"({h2(grid1, (0, 0), (7, 6)):.4f})")
    check("tie-break order is E, N, W, S", [d[0] for d in DIRECTIONS] == ["East", "North", "West", "South"])

    traced = gbfs(grid1, start1, goal1, "h1", 64, 64)
    first = traced["iterations"][0]
    check("iteration 1 ties East and South at h = 12 and selects East (1, 0)",
          first["selected"] == (1, 0) and "tie" in first["reason"], f"({first['selected']}; {first['reason']})")
    text = format_iteration(first, "gbfs", grid1, start1, goal1)
    check("iteration log lists all eight items including the updated grid",
          all(tag in text for tag in ["1. Current", "2. OPEN", "3. CLOSED", "4. Available", "5. Calculated",
                                      "6. Selected", "7. Reason", "8. Updated environment grid"]))

    same_all = True
    for label, kind, hn in ALGORITHMS:
        a = run_search(kind, hn, grid1, start1, goal1, 64, 64, trace=True)
        b = run_search(kind, hn, grid1, start1, goal1, 64, 64, trace=False)
        same_all = same_all and a["route"] == b["route"] and a["expanded"] == b["expanded"] \
            and a["generated"] == b["generated"] and a["peak_memory"] == b["peak_memory"]
    check("logging on and off give identical routes and counts", same_all)

    optimum1 = dijkstra_cost(grid1, start1, goal1)
    a1 = run_search("astar", "h1", grid1, start1, goal1, 64, 64)
    check("A* path cost equals the Dijkstra optimum on Test Case 1", a1["path_cost"] == optimum1,
          f"(A* {a1['path_cost']}, Dijkstra {optimum1})")
    all_valid = True
    for label, kind, hn in ALGORITHMS:
        r = run_search(kind, hn, grid1, start1, goal1, 64, 64)
        route_ok = all(not grid1.blocked(x, y) for x, y in r["route"]) and r["route"][0] == start1 \
            and r["route"][-1] == goal1 and all(manhattan(r["route"][i], r["route"][i + 1]) == 1
                                                for i in range(len(r["route"]) - 1))
        all_valid = all_valid and route_ok and r["off_route"] >= 0
    check("every route avoids X, moves one cell at a time and starts and ends correctly", all_valid)

    trap = parse_input(SELFTEST_TRAP)
    grid_t = Grid(trap["cells"], trap["costs"])
    g_t = run_search("gbfs", "h1", grid_t, trap["start"], trap["survivors"][0], 99, 99)
    a_t = run_search("astar", "h1", grid_t, trap["start"], trap["survivors"][0], 99, 99)
    opt_t = dijkstra_cost(grid_t, trap["start"], trap["survivors"][0])
    check("heuristic trap: GBFS-h1 cost is higher than A* cost, and A* is optimal",
          g_t["path_cost"] > a_t["path_cost"] and a_t["path_cost"] == opt_t,
          f"(GBFS {g_t['path_cost']}, A* {a_t['path_cost']}, optimum {opt_t})")

    p5 = parse_input("grid:\nS . X\nX X X\n. . E\nsurvivors: (2,2)\n")
    grid5 = Grid(p5["cells"], p5["costs"])
    for kind, hn in [("gbfs", "h1"), ("gbfs", "h2"), ("astar", "h1")]:
        r = run_search(kind, hn, grid5, p5["start"], p5["survivors"][0], 9, 9)
        check(f"no path reported by {kind}-{hn}", not r["found"] and r["expanded"] >= 1
              and dijkstra_cost(grid5, p5["start"], p5["survivors"][0]) is None, f"(expanded {r['expanded']})")

    # start (0,0) has two open neighbours (East and South); a capacity of 1 cannot hold both
    p6 = parse_input("grid:\nS . . E\n. . . .\nsurvivors: (3,0)\n")
    grid6 = Grid(p6["cells"], p6["costs"])
    try:
        r6 = run_search("gbfs", "h1", grid6, p6["start"], p6["survivors"][0], 1, 64)
        check("OPEN capacity error handled inside search", True, "(search returned without a crash)")
    except Exception as exc:  # the search must never crash on a full structure
        check("OPEN capacity error handled inside search", False, str(exc))
        r6 = {"found": True, "reason": ""}
    check("tiny OPEN capacity reports 'OPEN is full'", (not r6["found"]) and "full" in r6["reason"],
          f"({r6['reason']})")

    open_grid = parse_input("grid:\nS . . E\n. . . .\n")
    grid7 = Grid(open_grid["cells"], open_grid["costs"])
    a7 = run_search("astar", "h1", grid7, open_grid["start"], open_grid["survivors"][0], 99, 99)
    g7 = run_search("gbfs", "h1", grid7, open_grid["start"], open_grid["survivors"][0], 99, 99)
    check("A* cost <= GBFS cost on an open grid", a7["found"] and g7["found"] and a7["path_cost"] <= g7["path_cost"],
          f"(A* {a7['path_cost']}, GBFS {g7['path_cost']})")

    # --- other features
    check("nearest-first order from (0,0) among (7,6), (7,0), (2,7) is (7,0)",
          nearest_first((0, 0), [(7, 6), (7, 0), (2, 7)]) == (7, 0))
    model_b = AdjacencyModel(grid1)
    same_b = all(run_search(kind, hn, grid1, start1, goal1, 64, 64, trace=False)["route"]
                 == run_search(kind, hn, model_b, start1, goal1, 64, 64, trace=False)["route"]
                 for _, kind, hn in ALGORITHMS)
    check("Model B (adjacency list) gives the same routes as Model A", same_b)
    check("median timing returns a positive number",
          measure_time("gbfs", "h1", grid1, start1, goal1, 64, 64, 3) > 0)
    return failures


# ------------------------------------------------------------------ 11. main
def _safe_name(text):
    return text.replace("*", "star").replace(" ", "_")


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="PS04 rescue robot: GBFS (h1, h2) and A* (h1)")
    parser.add_argument("--input", default=os.path.join(here, "inputPS04.txt"))
    parser.add_argument("--output", default=os.path.join(here, "outputPS04.txt"))
    parser.add_argument("--selftest", action="store_true", help="run boundary, error and correctness tests only")
    parser.add_argument("--experiments", action="store_true",
                        help="run the complexity experiments on random grids (writes experimentsPS04.txt and a plot)")
    parser.add_argument("--repeats", type=int, default=30,
                        help="timing: median of this many runs with logging off (default 30)")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        print("ERROR: --repeats must be at least 1")
        return 2

    if args.selftest:
        lines = []
        failures = run_self_tests(lines)
        print("\n".join(lines))
        print(f"Self-tests: {len(lines) - failures} passed, {failures} failed")
        return 1 if failures else 0

    out_dir = os.path.dirname(os.path.abspath(args.output))
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        print(f"ERROR: cannot create the output folder '{out_dir}': {exc}")
        return 3

    if args.experiments:
        print(run_experiments(out_dir))
        return 0

    path_in = args.input
    if not os.path.exists(path_in):
        alt = os.path.join(os.getcwd(), os.path.basename(path_in))
        if os.path.exists(alt):
            path_in = alt
        elif sys.stdin is not None and sys.stdin.isatty():
            try:
                typed = input(f"Input file '{args.input}' not found. Enter the path to the input file: ").strip()
                path_in = typed or path_in
            except (EOFError, KeyboardInterrupt, OSError):
                pass                          # no usable keyboard: fall through to the clear error below
    try:
        # utf-8-sig accepts files with or without a byte-order mark (Windows editors add one)
        with open(path_in, encoding="utf-8-sig") as fh:
            text = fh.read()
    except OSError as exc:
        print(f"ERROR: cannot read input file '{path_in}': {exc}")
        return 2

    def write_text(path, content):
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(content)
            return True
        except OSError as exc:
            print(f"ERROR: cannot write '{path}': {exc}")
            return False

    data = parse_input(text)
    if data["fatal"]:
        print("INPUT ERRORS (fix these and rerun):")
        for m in data["fatal"]:
            print("  - " + m)
        write_text(args.output, "INPUT ERRORS\n" + "\n".join("- " + m for m in data["fatal"]) + "\n")
        return 1
    grid = Grid(data["cells"], data["costs"])
    if os.name == "nt":
        os.system("")                         # lets the Windows console show ANSI colours
    if sys.stdout.isatty():
        print(ansi_grid(grid, data["start"], data["survivors"]))

    sequences = {}
    for label, kind, heur_name in ALGORITHMS:
        sequences[label] = rescue_sequence(kind, heur_name, grid, data["start"], data["survivors"],
                                           data["capacity"], data["capacity"], args.repeats)
    first_results = [sequences[label][0] for label, _, _ in ALGORITHMS if sequences[label]]

    # Images go to a folder named after the output file, so two runs never overwrite each other's pictures.
    stem = os.path.splitext(os.path.basename(args.output))[0]
    image_dir = os.path.join(out_dir, stem + "_images")
    image_files, heat_files = [], []
    try:
        os.makedirs(image_dir, exist_ok=True)
    except OSError as exc:
        print(f"WARNING: cannot create the image folder '{image_dir}': {exc}; images are skipped")
        image_dir = None
    if image_dir:
        path_env = environment_image(grid, data["start"], data["survivors"],
                                     os.path.join(image_dir, "initial_environment.png"))
        if path_env:
            image_files.append(path_env)
        for res in first_results:
            if res["found"]:
                explored = res["iterations"][-1]["closed_after"]
                img = route_image(grid, res, explored, os.path.join(
                    image_dir, f"route_{_safe_name(res['algorithm'])}_survivor_{res['goal'][0]}_{res['goal'][1]}.png"))
                if img:
                    image_files.append(img)
        for survivor in data["survivors"]:
            heat_files.extend(heatmap_images(grid, survivor, image_dir))

    self_lines = []
    failures = run_self_tests(self_lines)
    extra = ["== Model B (adjacency list) compared with Model A (implicit grid), first survivor =="]
    if data["survivors"]:
        extra.append(model_comparison_text(model_comparison_data(
            grid, data["start"], data["survivors"][0], data["capacity"], args.repeats)))
    extra += ["", "== Self-tests =="] + self_lines + [f"Self-tests: {len(self_lines) - failures} passed, {failures} failed"]
    if not first_results:
        print("No valid survivor to rescue (see the messages above).")
    report_lines_ok = True
    try:
        write_report(args.output, data, grid, sequences, first_results, heat_files, image_files, extra, args.repeats)
    except OSError as exc:
        print(f"ERROR: cannot write '{args.output}': {exc}")
        report_lines_ok = False

    print(f"Written: {args.output}" if report_lines_ok else "Output file was not written.")
    for note in data["notes"]:
        print("Note: " + note)
    for s in data["skipped"]:
        print("Skipped: " + s)
    for label, _, _ in ALGORITHMS:
        for res in sequences[label]:
            status = (f"found, steps {res['length']}, cost {res['path_cost']}, hazards {res['fire'] + res['gas']}, "
                      f"{'optimal' if res['optimal'] else 'not optimal'}"
                      if res["found"] else f"NOT FOUND ({res['reason']})")
            print(f"{label:<9} survivor {res['goal']}: {status}; expanded {res['expanded']}, "
                  f"median time {res['time_ms']:.4f} ms")
    print(f"Self-tests: {len(self_lines) - failures} passed, {failures} failed")
    if image_files or heat_files:
        print("Images: " + ", ".join(os.path.basename(f) for f in image_files + heat_files))
    if not first_results or not report_lines_ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
