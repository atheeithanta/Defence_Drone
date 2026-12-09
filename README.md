# Defence Drone – Autonomous Disaster-Rescue Robot (PS04)

An autonomous rescue robot searches an 8 × 8 earthquake-damaged building grid for a trapped
survivor, using **Greedy Best-First Search (GBFS)** with two heuristics and **A\*** (optional) with
the first heuristic. The program logs every iteration and compares the algorithms on path quality,
efficiency, completeness and optimality.

| Algorithm | Heuristic |
|-----------|-----------|
| GBFS-h1   | h1 = Manhattan distance |
| GBFS-h2   | h2 = D(n,g) × Ravg(n,g) (risk-aware regional heuristic) |
| A\*-h1    | f = g + h1 |

---

## 1. Problem summary

* Start: `(0,0)`, survivor: `(7,6)`. Coordinates are **(x, y) = (column, row)**; the origin is the top-left cell, North = row − 1.
* Moves: North, East, South, West only (no diagonals); the robot stays inside the grid.
* Tie-break priority for equal heuristic values: **East → North → West → South**.
* Transition costs: Safe `.`/`S`/`E` = 1, Gas `G` = 5, Fire `F` = 7, Collapsed `X` = not traversable.
* The initial grid is never modified by any search.

Test Case 1 grid (`inputPS04.txt`):

```
    0 1 2 3 4 5 6 7
 0  S . . F . . . .
 1  . G . F . X . .
 2  . . . . . X G .
 3  X X . G . . . .
 4  . . . . X . . .
 5  . G . . . X . .
 6  . . X . . . . E
 7  . . . G . . X .
```

## 2. Repository contents

| File / folder | Purpose |
|---------------|---------|
| `PS04.py` | Single-file implementation (parser, grid, bounded OPEN/CLOSED, heuristics, GBFS, A\*, reports, self-tests, experiments) |
| `inputPS04.txt` | Input used for testing (Test Case 1) |
| `outputPS04.txt` | Generated output: iteration logs, route visuals, metrics, answers to the guided questions |
| `outputPS04_images/` | Initial environment, final routes (GBFS-h1, GBFS-h2, A\*-h1) and heatmaps for h1 and h2 |
| `experimentsPS04.txt`, `experiments_results.csv` | Experimental complexity study on random grids (8, 16, 32) |
| `G164_Contribution.xlsx` | Contribution sheet (Student Registration Number, Name, Percentage of contribution) |

## 3. How to run

Requires Python 3.8+. `matplotlib` is optional; without it only the text output is produced and the images are skipped.

```bash
pip install matplotlib                      # optional, for PNG images
python PS04.py                              # reads inputPS04.txt, writes outputPS04.txt + images
python PS04.py --input in.txt --output out.txt
python PS04.py --repeats 30                 # timing = median of 30 runs, logging off (default 30)
python PS04.py --selftest                   # boundary, error and correctness tests (32 tests)
python PS04.py --experiments                # complexity study on random grids
```

Exit codes: `0` success, `1` input/search failure, `2` unreadable input or bad option, `3` cannot create the output folder.

## 4. Input format (`inputPS04.txt`)

Nothing is hard-coded; the grid, start, survivors and costs are all read from the file. Lines starting with `#` are comments.

```
rows: 8                  # optional, must match the grid
cols: 8                  # optional
grid:                    # optional keyword; one line per row
S . . F . . . .
...
start: 0,0               # optional, default = the S cell
survivors: (7,6)         # one or more (x,y) pairs, default = the E cells
capacity: 64             # optional OPEN/CLOSED capacity, default = rows x cols
costs: . 1 G 5 F 7 X inf # optional cost overrides (must be positive)
```

Symbols: `S` start, `E` survivor, `.` safe, `G` gas, `F` fire, `X` collapsed. Cells may be space/comma separated or compact (`S..F....`), with optional row labels.

## 5. Design

### Data structures
* `Grid` – 2-D cell array with `cost()`, `blocked()` and bounds checks.
* `BoundedPriorityQueue` – OPEN list (heap keyed by heuristic for GBFS, by f = g + h for A\*, with a direction/insertion tie-break).
* `BoundedSet` – CLOSED list.
* Both raise `StructureFullError` / `StructureEmptyError` with clear messages when full or empty, as the assignment requires.
* `AdjacencyModel` – alternate model (explicit adjacency lists) used for the "alternate modelling" comparison.

### Heuristics
* **h1(n) = |xn − xg| + |yn − yg|**
* **h2(n) = D(n,g) × Ravg(n,g)**, where Ravg is the mean transition cost of the cells inside the bounding rectangle between n and the goal (both corners included).
  *Documented assumption:* Ci is the transition cost (1/5/7) of each cell, and collapsed cells are excluded from the average (if the rectangle has no traversable cell, h2 = ∞).
  Worked check at the start: h2(0,0) = 13 × 88/56 ≈ 20.43.

### GBFS pseudocode
```
OPEN  <- priority queue keyed by h; insert start
CLOSED <- empty
while OPEN not empty:
    n <- pop lowest h (ties: East, North, West, South)
    add n to CLOSED
    if n == goal: return route(n)
    for each move in [East, North, West, South]:
        m <- neighbour; skip if outside grid, collapsed, or in CLOSED/OPEN
        parent[m] <- n; insert m into OPEN with key h(m)
return FAILURE
```

### A\* pseudocode
```
OPEN keyed by f = g + h1; g(start) = 0
while OPEN not empty:
    n <- pop lowest f (ties: E, N, W, S)
    if n == goal: return route(n)
    add n to CLOSED
    for each valid neighbour m (not X, inside grid):
        g' <- g(n) + cost(m)
        if m not in CLOSED and (m not in OPEN or g' < g(m)):
            g(m) <- g'; parent[m] <- n; insert/update m with f = g' + h1(m)
return FAILURE
```

### Execution flow
```
read input -> validate -> build Grid -> show initial environment
   -> for each algorithm (GBFS-h1, GBFS-h2, A*-h1):
        search with iteration log (OPEN, CLOSED, neighbours, h values, selected node, reason, grid)
        -> route + metrics -> timing (median of N runs, logging off)
   -> multi-survivor (nearest-first) -> images/heatmaps
   -> self-tests -> Model A vs Model B comparison -> write outputPS04.txt
```

## 6. Output produced

For every iteration the log shows: (1) current robot location, (2) OPEN list, (3) CLOSED list, (4) neighbours, (5) heuristic values, (6) selected next location, (7) reason for selection, (8) updated grid (`R` robot, `o` frontier, `*` explored, `+` final route).

Final route report: path, steps, fire and gas cells encountered, accumulated risk cost, total path cost, final heuristic value, and the optimality check against a Dijkstra reference.

Metric definitions (identical for all algorithms): nodes expanded = moved OPEN→CLOSED (goal included); memory = max(|OPEN| + |CLOSED|); path cost = sum of costs of cells entered (start excluded); execution time = median of N runs.

## 7. Results – Test Case 1

| Algorithm | Nodes expanded | Memory (OPEN+CLOSED) | Path cost | Path length | Hazards (F/G) | Optimal |
|-----------|---------------:|---------------------:|----------:|------------:|:-------------:|:-------:|
| GBFS-h1 | 14 | 24 | 19 | 13 | 1 (1/0) | No |
| GBFS-h2 | 14 | 25 | 13 | 13 | 0 | Yes |
| A\*-h1 | 30 | 42 | 13 | 13 | 0 | Yes |

Execution time is machine-dependent and is recorded in `outputPS04.txt`; all three run in a couple of milliseconds or less.

**Guided questions**
1. *Does GBFS-h1 pick a shorter route than GBFS-h2?* No – both take 13 steps, but h1's route costs 19 versus 13 for h2.
2. *Does h2 reduce hazards entered?* Yes – 0 versus 1 (a fire cell).
3. *Does A\* find a lower-cost route than both GBFS runs?* Lower than GBFS-h1 (13 vs 19), equal to GBFS-h2 (13).
4. *Which expands the fewest nodes?* GBFS-h1 and GBFS-h2 tie at 14; A\* expands 30.

**Completeness:** all three algorithms reach the survivor on Test Case 1; on unreachable survivors (random-grid experiments) all correctly report "not found" (45/45 runs consistent).

## 8. Complexity (b ≤ 4 branching factor, d solution depth, m maximum depth, N cells)

| | Time | Space | Complete | Optimal |
|-|------|-------|:--------:|:-------:|
| GBFS | worst O(b^m); on a grid with a heap and CLOSED set O(N log N) | O(N) | Yes (graph search, finite grid) | No |
| A\* (h1) | O(b^d) worst case; O(N log N) on a grid | O(N) | Yes | Yes with h1 (admissible, min step cost 1) |

Experimental growth (`experimentsPS04.txt`): GBFS expansions grow roughly N^0.77, A\* roughly N^0.94 over 8/16/32 grids. A\* expands far more nodes (about 73 % off-route) than GBFS (6–9 %) but always returned the optimal cost in those runs. h2 is not admissible, so GBFS-h2 carries no optimality guarantee.

## 9. Error handling and validation
Covered by the 32 built-in self-tests: full/empty OPEN and CLOSED, ragged or unknown-symbol grids, survivor on a collapsed cell, survivor equal to the start or outside the grid, start out of bounds, non-positive costs, missing input/output files, and unreachable survivors.

## 10. Multiple survivors and alternate model
* Multiple survivors listed in `survivors:` are rescued **nearest-first** (Manhattan) from the robot's current position.
* **Alternate model (Model B):** explicit adjacency lists instead of the implicit grid. It gives identical routes and expansions; building it costs extra memory (about 10 KB for 224 neighbour entries) with no meaningful speed gain – see the comparison table in `outputPS04.txt`.

## 11. Status against the assignment checklist

| Requirement | Status |
|-------------|:------:|
| Executable single `.py` file, modular and commented | Done |
| Initial environment visualisation (icons/colours) | Done |
| GBFS with h1 and h2, tie-break E-N-W-S | Done |
| A\* with h1 | Done |
| Iteration-wise logs with OPEN/CLOSED, heuristics, reason, grid | Done |
| Final path visualisations and heatmaps | Done |
| Performance table (7 metrics), completeness, optimality | Done |
| Complexity analysis (theory and experiments) | Done |
| Inefficient-exploration analysis (off-route expansions) | Done |
| Multiple-survivor simulation | Done |
| `inputPS04.txt` / `outputPS04.txt` | Done |
| Contribution sheet | Done (single member, 100 %) |
| **PEAS analysis** | Not in the code/output – add to the design PDF (draft below) |
| **Design document** `designPS04_G164.pdf` (scanned, ≤ 4 pages, incl. alternate model) | To be prepared separately |
| **Complexity plot** `complexity_loglog.png` | Produced by `--experiments` but missing from the folder – re-run to include it |
| Final zip `G164_A1_PS04_<ID>.zip` | Create at submission |

### PEAS (for the design document)
* **Performance measure:** survivor reached, path cost, hazards entered, nodes expanded, time, memory.
* **Environment:** 8 × 8 grid with safe, gas, fire and collapsed cells; static, discrete, fully known to the planner, single agent.
* **Actuators:** move N/E/S/W one cell.
* **Sensors:** current position, cell types and costs of neighbouring cells, survivor location.

## 12. Notes
* Evaluation inputs may differ from `inputPS04.txt`; the program reads everything from the input file and hard-codes no grid values.
