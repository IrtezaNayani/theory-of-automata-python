#!/usr/bin/env python3
import sys, json, os, copy
from collections import deque, defaultdict
from typing import Dict, Set, FrozenSet, List, Optional, Tuple
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QTextEdit, QTabWidget,
    QSplitter, QFrame, QScrollArea, QTableWidget, QTableWidgetItem,
    QHeaderView, QFileDialog, QMessageBox, QComboBox, QGroupBox,
    QGridLayout, QSizePolicy, QDialog, QDialogButtonBox,
    QListWidget, QListWidgetItem, QCheckBox, QSpacerItem
)
from PyQt6.QtCore import Qt, QSize, QTimer, QThread, pyqtSignal, QRectF, QPointF
from PyQt6.QtGui import (
    QPainter, QPen, QBrush, QColor, QFont, QFontDatabase,
    QPainterPath, QLinearGradient, QRadialGradient, QPolygonF,
    QPixmap, QPalette, QIcon, QCursor
)
import math

# ── Automata Engine (same logic as CLI version) ─────────────────────────────
EPSILON = "ε"

class Automaton:
    def __init__(self, name="M"):
        self.name = name
        self.states: Set[str] = set()
        self.alphabet: Set[str] = set()
        self.transitions: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
        self.start_state: Optional[str] = None
        self.accept_states: Set[str] = set()
        self.is_nfa: bool = False

    def add_state(self, state, is_start=False, is_accept=False):
        self.states.add(state)
        if is_start: self.start_state = state
        if is_accept: self.accept_states.add(state)

    def add_transition(self, fr, sym, to):
        if sym.lower() in ("eps","epsilon","e","ε"): sym = EPSILON
        self.states.add(fr); self.states.add(to)
        if sym != EPSILON: self.alphabet.add(sym)
        self.transitions[fr][sym].add(to)
        if len(self.transitions[fr][sym]) > 1: self.is_nfa = True

    def kind(self): return "NFA" if self.is_nfa else "DFA"

    def epsilon_closure(self, states) -> FrozenSet[str]:
        closure = set(states); stack = list(states)
        while stack:
            s = stack.pop()
            for t in self.transitions[s].get(EPSILON, set()):
                if t not in closure: closure.add(t); stack.append(t)
        return frozenset(closure)

    def move(self, states, symbol) -> FrozenSet[str]:
        result = set()
        for s in states: result |= self.transitions[s].get(symbol, set())
        return frozenset(result)

    def simulate(self, input_string, verbose=True):
        steps = []
        if self.is_nfa:
            current = self.epsilon_closure({self.start_state})
            steps.append(("start", set(current), "ε-closure(start)"))
            for ch in input_string:
                if ch not in self.alphabet:
                    steps.append(("error", set(), f"'{ch}' not in alphabet"))
                    return False, steps
                moved = self.move(current, ch)
                current = self.epsilon_closure(moved)
                acc = bool(current & self.accept_states)
                steps.append(("step", set(current), ch, acc))
            accepted = bool(current & self.accept_states)
        else:
            current = self.start_state
            steps.append(("start", {current}, "start"))
            for ch in input_string:
                if ch not in self.alphabet:
                    steps.append(("error", set(), f"'{ch}' not in alphabet"))
                    return False, steps
                nexts = self.transitions[current].get(ch, set())
                if not nexts:
                    steps.append(("dead", set(), ch))
                    return False, steps
                current = next(iter(nexts))
                acc = current in self.accept_states
                steps.append(("step", {current}, ch, acc))
            accepted = current in self.accept_states
        steps.append(("result", set(), "accepted" if accepted else "rejected"))
        return accepted, steps

    def get_transition_table(self):
        symbols = sorted(self.alphabet)
        if any(EPSILON in d for d in self.transitions.values()): symbols.append(EPSILON)
        rows = []
        for state in sorted(self.states):
            row = []
            for sym in symbols:
                ts = self.transitions[state].get(sym, set())
                row.append(",".join(sorted(ts)) if ts else "∅")
            rows.append((state, row))
        return symbols, rows

    def to_dict(self):
        return {
            "name": self.name,
            "states": sorted(self.states),
            "alphabet": sorted(self.alphabet),
            "start_state": self.start_state,
            "accept_states": sorted(self.accept_states),
            "transitions": {s: {sym: sorted(ts) for sym, ts in m.items()} for s, m in self.transitions.items()},
            "is_nfa": self.is_nfa,
        }

    @classmethod
    def from_dict(cls, d):
        m = cls(d["name"]); m.states = set(d["states"]); m.alphabet = set(d["alphabet"])
        m.start_state = d["start_state"]; m.accept_states = set(d["accept_states"])
        m.is_nfa = d.get("is_nfa", False)
        for s, sm in d["transitions"].items():
            for sym, ts in sm.items():
                for t in ts: m.transitions[s][sym].add(t)
        return m

def nfa_to_dfa(nfa: Automaton) -> Automaton:
    log = []
    dfa = Automaton(name=f"{nfa.name}_DFA"); dfa.alphabet = set(nfa.alphabet)
    def sname(fs): return "{" + ",".join(sorted(fs)) + "}"
    start_c = nfa.epsilon_closure({nfa.start_state})
    sn = sname(start_c); dfa.start_state = sn; dfa.states.add(sn)
    if start_c & nfa.accept_states: dfa.accept_states.add(sn)
    queue = deque([start_c]); visited = {start_c}
    while queue:
        cur = queue.popleft(); cn = sname(cur)
        for sym in sorted(nfa.alphabet):
            moved = nfa.move(cur, sym); cl = nfa.epsilon_closure(moved)
            if not cl: continue
            nn = sname(cl)
            log.append(f"  δ({cn}, '{sym}') = {nn}")
            dfa.transitions[cn][sym].add(nn)
            if cl not in visited:
                visited.add(cl); queue.append(cl); dfa.states.add(nn)
                if cl & nfa.accept_states: dfa.accept_states.add(nn)
    return dfa, log

def minimize_dfa(dfa: Automaton):
    log = []
    states = sorted(dfa.states); n = len(states); idx = {s: i for i, s in enumerate(states)}
    dist = [[False]*n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            if (states[i] in dfa.accept_states) != (states[j] in dfa.accept_states):
                dist[i][j] = True
    changed = True
    while changed:
        changed = False
        for i in range(n):
            for j in range(i):
                if dist[i][j]: continue
                for sym in dfa.alphabet:
                    ti = next(iter(dfa.transitions[states[i]].get(sym, {None})))
                    tj = next(iter(dfa.transitions[states[j]].get(sym, {None})))
                    if ti is None or tj is None:
                        if ti != tj: dist[i][j] = True; changed = True; break
                        continue
                    a, b = idx[ti], idx[tj]
                    if a > b: a, b = b, a
                    if dist[b][a]: dist[i][j] = True; changed = True; break
    parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y):
        px, py = find(x), find(y)
        if px != py: parent[px] = py
    for i in range(n):
        for j in range(i):
            if not dist[i][j]: union(i, j)
    groups = defaultdict(list)
    for i, s in enumerate(states): groups[find(i)].append(s)
    rep = {}
    for members in groups.values():
        name = "{" + ",".join(sorted(members)) + "}"
        for m in members: rep[m] = name
    log.append(f"Original: {n} states  →  Minimized: {len(groups)} states")
    for members in groups.values():
        name = "{" + ",".join(sorted(members)) + "}"
        log.append(f"  Class: {name}")
    min_dfa = Automaton(name=f"{dfa.name}_min"); min_dfa.alphabet = set(dfa.alphabet)
    min_dfa.start_state = rep[dfa.start_state]
    for s in dfa.states:
        ns = rep[s]; min_dfa.states.add(ns)
        if s in dfa.accept_states: min_dfa.accept_states.add(ns)
        for sym, ts in dfa.transitions[s].items():
            for t in ts: min_dfa.transitions[ns][sym].add(rep[t])
    return min_dfa, log

# Thompson's construction
class _C:
    _n = 0
    @classmethod
    def next(cls):
        cls._n += 1; return f"q{cls._n}"

def _basic(sym):
    n = Automaton(); s, a = _C.next(), _C.next()
    n.add_state(s, is_start=True); n.add_state(a, is_accept=True)
    n.add_transition(s, sym, a); n.start_state = s; return n

def _cat(n1, n2):
    m = Automaton(); m.states = n1.states | n2.states; m.alphabet = n1.alphabet | n2.alphabet
    for s, sm in {**n1.transitions, **n2.transitions}.items():
        for sym, ts in sm.items(): m.transitions[s][sym] |= ts
    m.start_state = n1.start_state
    for a in n1.accept_states: m.transitions[a][EPSILON].add(n2.start_state)
    m.accept_states = n2.accept_states; m.is_nfa = True; return m

def _alt(n1, n2):
    m = Automaton(); s, a = _C.next(), _C.next()
    m.states = n1.states | n2.states | {s, a}; m.alphabet = n1.alphabet | n2.alphabet
    for src, sm in {**n1.transitions, **n2.transitions}.items():
        for sym, ts in sm.items(): m.transitions[src][sym] |= ts
    m.transitions[s][EPSILON] |= {n1.start_state, n2.start_state}
    for acc in n1.accept_states | n2.accept_states: m.transitions[acc][EPSILON].add(a)
    m.start_state = s; m.accept_states = {a}; m.is_nfa = True; return m

def _star(n):
    m = Automaton(); s, a = _C.next(), _C.next()
    m.states = n.states | {s, a}; m.alphabet = n.alphabet
    for src, sm in n.transitions.items():
        for sym, ts in sm.items(): m.transitions[src][sym] |= ts
    m.transitions[s][EPSILON] |= {n.start_state, a}
    for acc in n.accept_states: m.transitions[acc][EPSILON] |= {n.start_state, a}
    m.start_state = s; m.accept_states = {a}; m.is_nfa = True; return m

def regex_to_nfa(pattern):
    _C._n = 0
    def add_dot(r):
        res = []
        for i, ch in enumerate(r):
            res.append(ch)
            if i+1 < len(r):
                nxt = r[i+1]
                if ch not in ('(','|') and nxt not in (')','|','*','+','?'): res.append('.')
        return "".join(res)
    def prec(op): return {'|':1,'.':2,'*':3,'+':3,'?':3}.get(op, 0)
    def postfix(r):
        out, ops = [], []
        for ch in r:
            if ch == '(': ops.append(ch)
            elif ch == ')':
                while ops and ops[-1] != '(': out.append(ops.pop())
                ops.pop()
            elif ch in ('|','.','*','+','?'):
                while ops and ops[-1] != '(' and prec(ops[-1]) >= prec(ch): out.append(ops.pop())
                ops.append(ch)
            else: out.append(ch)
        while ops: out.append(ops.pop())
        return "".join(out)
    pf = postfix(add_dot(pattern)); stack = []
    for ch in pf:
        if ch == '.': n2, n1 = stack.pop(), stack.pop(); stack.append(_cat(n1, n2))
        elif ch == '|': n2, n1 = stack.pop(), stack.pop(); stack.append(_alt(n1, n2))
        elif ch == '*': stack.append(_star(stack.pop()))
        elif ch == '+': n = stack.pop(); stack.append(_cat(copy.deepcopy(n), _star(n)))
        elif ch == '?': n = stack.pop(); stack.append(_alt(n, _basic(EPSILON)))
        else: stack.append(_basic(ch))
    r = stack[0]; r.name = f"NFA({pattern})"; return r

def gen_strings(dfa, max_len=6, count=20):
    results = []; queue = deque([(dfa.start_state, "")])
    while queue and len(results) < count:
        state, s = queue.popleft()
        if len(s) > max_len: continue
        if state in dfa.accept_states: results.append(s if s else "ε")
        for sym in sorted(dfa.alphabet):
            for nxt in dfa.transitions[state].get(sym, set()): queue.append((nxt, s+sym))
    return results

# ── NFA → DFA: Table Filling Method ─────────────────────────────────────────
def nfa_to_dfa_table(nfa: Automaton):
    """
    NFA → DFA via Table Filling (same result as subset construction,
    presented row-by-row as a visible table being built).
    Returns (dfa, log) where log is list of strings showing each table row.
    """
    log = []
    symbols = sorted(nfa.alphabet)
    log.append(f"{'NFA State Set':<28} " + "  ".join(f"{s:<20}" for s in symbols) + "  Accept?")
    log.append("─" * (28 + 22 * len(symbols) + 10))

    def sname(fs): return "{" + ",".join(sorted(fs)) + "}"

    dfa = Automaton(name=f"{nfa.name}_DFA_table")
    dfa.alphabet = set(nfa.alphabet)

    start_cl = nfa.epsilon_closure({nfa.start_state})
    dfa.start_state = sname(start_cl)
    dfa.states.add(sname(start_cl))
    if start_cl & nfa.accept_states:
        dfa.accept_states.add(sname(start_cl))

    queue = deque([start_cl]); visited = {start_cl}

    while queue:
        cur = queue.popleft()
        cn  = sname(cur)
        row_cells = []
        for sym in symbols:
            moved = nfa.move(cur, sym)
            cl    = nfa.epsilon_closure(moved)
            nn    = sname(cl) if cl else "∅"
            row_cells.append(nn)
            if cl:
                dfa.transitions[cn][sym].add(nn)
                if cl not in visited:
                    visited.add(cl); queue.append(cl)
                    dfa.states.add(nn)
                    if cl & nfa.accept_states:
                        dfa.accept_states.add(nn)
        accept_mark = "✓" if cn in dfa.accept_states else ""
        start_mark  = "→" if cn == dfa.start_state  else " "
        row = f"{start_mark}{cn:<27} " + "  ".join(f"{c:<20}" for c in row_cells) + f"  {accept_mark}"
        log.append(row)

    return dfa, log


# ── NFA → DFA: State Merging Method ─────────────────────────────────────────
def nfa_to_dfa_merge(nfa: Automaton):
    """
    NFA → DFA via State Merging.
    Iteratively finds non-deterministic transitions and merges target states.
    Returns (dfa, log).
    """
    log = []
    import copy as _copy

    def sname(fs): return "{" + ",".join(sorted(fs)) + "}" if len(fs) > 1 else next(iter(fs))

    # Start with a copy of the NFA transitions, replacing set-valued targets with merged names
    # Step 1: resolve all ε-closures first
    log.append("Step 1 — Resolve ε-closures for all states")
    closures = {}
    for s in nfa.states:
        cl = nfa.epsilon_closure({s})
        closures[s] = cl
        if cl != {s}:
            log.append(f"  ε-closure({s}) = {set(cl)}")

    # Step 2: build initial transition map using ε-closures
    log.append("Step 2 — Build transitions using ε-closures")
    trans: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    for s in nfa.states:
        for sym in nfa.alphabet:
            reachable = set()
            for t in closures[s]:
                reachable |= nfa.epsilon_closure(nfa.move({t}, sym))
            if reachable:
                trans[s][sym] = reachable

    # Step 3: merge non-deterministic transitions
    log.append("Step 3 — Merge non-deterministic transitions")
    # Use subset construction internally but log it as merges
    dfa = Automaton(name=f"{nfa.name}_DFA_merge")
    dfa.alphabet = set(nfa.alphabet)

    start_cl = nfa.epsilon_closure({nfa.start_state})
    start_nm = sname(start_cl)
    dfa.start_state = start_nm
    dfa.states.add(start_nm)
    if start_cl & nfa.accept_states:
        dfa.accept_states.add(start_nm)

    queue = deque([start_cl]); visited = {start_cl}; step = 1

    while queue:
        cur = queue.popleft()
        cn  = sname(cur)
        for sym in sorted(nfa.alphabet):
            moved = nfa.move(cur, sym)
            cl    = nfa.epsilon_closure(moved)
            if not cl: continue
            nn = sname(cl)
            if len(cl) > 1:
                log.append(f"  Merge step {step}: δ({cn}, '{sym}') = {set(cl)} → merged as '{nn}'")
                step += 1
            else:
                log.append(f"  δ({cn}, '{sym}') = '{nn}'  (no merge needed)")
            dfa.transitions[cn][sym].add(nn)
            if cl not in visited:
                visited.add(cl); queue.append(cl)
                dfa.states.add(nn)
                if cl & nfa.accept_states:
                    dfa.accept_states.add(nn)

    log.append(f"Step 4 — Done. {len(dfa.states)} DFA states created.")
    return dfa, log


# ── Canvas Widget: Draws the automaton diagram ──────────────────────────────
class AutomatonCanvas(QWidget):
    """
    Automaton diagram canvas.
    - BFS layered layout (left-to-right)
    - Straight edges for forward-only transitions
    - Curved edges for bidirectional pairs (one above, one below)
    - Long skip-edges curved to avoid passing through intermediate states
    - Drag to reposition states
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.automaton: Optional[Automaton] = None
        self.positions: Dict[str, QPointF] = {}
        self.highlighted: Set[str] = set()
        self.setMinimumSize(500, 380)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._drag_state  = None
        self._drag_offset = QPointF()
        self._user_moved: Set[str] = set()
        self.setMouseTracking(True)

    # ── public API ───────────────────────────────────────────────────────────

    def set_automaton(self, m: Automaton):
        self.automaton   = m
        self.highlighted = set()
        self._user_moved = set()
        self._layout_states()
        self.update()

    def highlight(self, states):
        self.highlighted = set(states)
        self.update()

    # ── layout ───────────────────────────────────────────────────────────────

    def _layout_states(self):
        if not self.automaton or not self.automaton.states:
            return
        W = self.width()  or 520
        H = self.height() or 380

        # BFS layers from start state
        layers: Dict[str, int] = {}
        start = self.automaton.start_state or sorted(self.automaton.states)[0]
        queue = deque([start]); layers[start] = 0
        while queue:
            cur = queue.popleft()
            for ts in self.automaton.transitions.get(cur, {}).values():
                for nxt in ts:
                    if nxt not in layers and nxt != cur:
                        layers[nxt] = layers[cur] + 1
                        queue.append(nxt)
        # unreachable states get their own layers
        max_l = max(layers.values(), default=0)
        for s in sorted(self.automaton.states):
            if s not in layers:
                max_l += 1; layers[s] = max_l

        # group by layer
        groups: Dict[int, List[str]] = defaultdict(list)
        for s, l in layers.items():
            groups[l].append(s)
        for l in groups:
            groups[l].sort()

        num_layers   = max(groups) + 1
        max_col_size = max(len(v) for v in groups.values())

        # dynamic radius based on longest state name
        max_name = max((len(s) for s in self.automaton.states), default=2)
        R = min(46, max(26, 8 + max_name * 6))
        self._R = R

        h_gap = max(R*2 + 55, (W - 80) / max(num_layers, 1))
        v_gap = max(R*2 + 45, (H - 80) / max(max_col_size, 1))

        total_w = (num_layers - 1) * h_gap
        total_h = (max_col_size - 1) * v_gap
        ox = (W - total_w) / 2
        oy = (H - total_h) / 2

        self.positions = {}
        for li, group in groups.items():
            col_h = (len(group) - 1) * v_gap
            for ri, state in enumerate(group):
                x = ox + li * h_gap
                y = oy + (total_h - col_h) / 2 + ri * v_gap
                self.positions[state] = QPointF(x, y)

    def resizeEvent(self, e):
        if self.automaton:
            old = dict(self.positions)
            self._layout_states()
            for s in self._user_moved:
                if s in old:
                    self.positions[s] = old[s]
        super().resizeEvent(e)

    # ── drag ─────────────────────────────────────────────────────────────────

    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        pos = e.position()
        R   = getattr(self, '_R', 30)
        for state, sp in self.positions.items():
            if math.hypot(pos.x()-sp.x(), pos.y()-sp.y()) < R + 8:
                self._drag_state  = state
                self._drag_offset = pos - sp
                return

    def mouseMoveEvent(self, e):
        if self._drag_state:
            self.positions[self._drag_state] = e.position() - self._drag_offset
            self._user_moved.add(self._drag_state)
            self.update()

    def mouseReleaseEvent(self, e):
        self._drag_state = None

    # ── paint ────────────────────────────────────────────────────────────────

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        # background + dot grid
        p.fillRect(self.rect(), QColor("#0d1117"))
        p.setPen(QPen(QColor("#161e2e"), 1))
        for gx in range(0, self.width(), 28):
            for gy in range(0, self.height(), 28):
                p.drawPoint(gx, gy)

        if not self.automaton:
            p.setPen(QColor("#444"))
            p.setFont(QFont("Consolas", 13))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "No automaton loaded.\nBuild one or load a demo.")
            return

        R = getattr(self, '_R', 30)

        # collect edges: (fr, to) -> label
        raw: Dict[tuple, List[str]] = defaultdict(list)
        for fr, sym_map in self.automaton.transitions.items():
            for sym, ts in sym_map.items():
                for to in ts:
                    raw[(fr, to)].append(sym)
        edge_labels = {k: ",".join(sorted(v)) for k, v in raw.items()}

        EC = QColor("#4a9eff")   # edge colour
        LC = QColor("#c8e0ff")   # label colour
        LB = QColor(13, 17, 23, 210)  # label background

        # draw edges (before states so states sit on top)
        for (fr, to), label in edge_labels.items():
            pos_fr = self.positions.get(fr)
            pos_to = self.positions.get(to)
            if pos_fr is None or pos_to is None:
                continue
            if fr == to:
                self._paint_loop(p, pos_fr, R, label, EC, LC, LB)
            else:
                bidir = (to, fr) in edge_labels
                skip  = self._passes_through_state(fr, to, R)
                if bidir:
                    # which side: canonical pair smaller->larger goes ABOVE (neg Y offset)
                    above = (fr < to)
                    self._paint_arc(p, pos_fr, pos_to, R, label, EC, LC, LB,
                                    above=above, perp=46)
                elif skip:
                    self._paint_arc(p, pos_fr, pos_to, R, label, EC, LC, LB,
                                    above=False, perp=68)
                else:
                    self._paint_straight(p, pos_fr, pos_to, R, label, EC, LC, LB)

        # start arrow
        ss = self.automaton.start_state
        if ss and ss in self.positions:
            sp    = self.positions[ss]
            ac    = QColor("#22cc88")
            arr_x = sp.x() - R - 50
            p.setPen(QPen(ac, 2.5))
            p.drawLine(QPointF(arr_x, sp.y()), QPointF(sp.x()-R-2, sp.y()))
            self._arrowhead(p, sp.x()-R, sp.y(), 1.0, 0.0, ac)

        # states
        for state in sorted(self.automaton.states):
            sp = self.positions.get(state)
            if sp:
                self._paint_state(p, sp, state, R)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _passes_through_state(self, fr: str, to: str, R: float) -> bool:
        """True if the straight line fr->to passes close to any other state."""
        p1 = self.positions[fr]; p2 = self.positions[to]
        dx = p2.x()-p1.x(); dy = p2.y()-p1.y()
        d2 = dx*dx + dy*dy
        if d2 < 1:
            return False
        for s, sp in self.positions.items():
            if s == fr or s == to:
                continue
            # parameter t of closest point on segment
            t = ((sp.x()-p1.x())*dx + (sp.y()-p1.y())*dy) / d2
            if 0.15 < t < 0.85:
                # perpendicular distance
                px = p1.x() + t*dx; py = p1.y() + t*dy
                if math.hypot(sp.x()-px, sp.y()-py) < R * 2.2:
                    return True
        return False

    def _paint_straight(self, p, p1: QPointF, p2: QPointF,
                        R, label, ec, lc, lb):
        dx = p2.x()-p1.x(); dy = p2.y()-p1.y()
        d  = math.hypot(dx, dy)
        if d < 1: return
        ux = dx/d; uy = dy/d

        sx = p1.x() + ux*R;  sy = p1.y() + uy*R
        ex = p2.x() - ux*R;  ey = p2.y() - uy*R

        p.setPen(QPen(ec, 2)); p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawLine(QPointF(sx, sy), QPointF(ex, ey))
        self._arrowhead(p, ex, ey, ux, uy, ec)

        # label: CW perpendicular offset = screen-above for rightward edges
        # CW-perp of (ux,uy) = (uy,-ux);  for rightward: (0,-1) = up on screen
        lx = (sx+ex)/2 + uy*16
        ly = (sy+ey)/2 + (-ux)*16
        self._label(p, lx, ly, label, lc, lb)

    def _paint_arc(self, p, p1, p2, R, label, ec, lc, lb, above, perp):
        # above=True  -> arc bows UPWARD on screen   (ctrl_y < mid_y)
        # above=False -> arc bows DOWNWARD on screen  (ctrl_y > mid_y)
        #
        # We derive the perpendicular using CW rotation of the edge direction:
        #   CW-perp of (ux,uy) = (uy, -ux)
        # For a rightward edge (ux=1,uy=0): CW-perp = (0,-1) = screen-UP.
        # 'above' then selects +CW (upward) or -CW (downward).
        #
        # CRITICALLY: we do NOT use CCW rotation here, because for the reverse
        # edge ux flips sign and CCW rotation would give the same screen direction,
        # making both arcs of a bidir pair bow the same way.
        # CW rotation ALSO flips when ux flips — so we need the 'above' flag
        # (which is set by fr<to, a constant for the pair) to override the sign.
        # The formula: sign = +1 if above else -1; px,py = sign*uy, sign*(-ux)
        # For q1->q2 (ux=+1,uy=0, above=True,  sign=+1): px=0, py=-1 -> UP   ✓
        # For q2->q1 (ux=-1,uy=0, above=False, sign=-1): px=0, py=-1*(-(-1))=+1 -> DOWN ✓
        # Wait: py = sign*(-ux) = (-1)*(-(-1)) = (-1)*(1) = -1 ... let me recalc:
        # q2->q1: ux=-1, sign=-1: py = sign*(-ux) = (-1)*(-(-1)) = (-1)*(1) = -1 (UP again!)
        #
        # The only thing that works: compute perp from CANONICAL direction (sorted pair)
        # and use above to flip the sign. The canonical perp is CONSTANT for both edges.
        dx = p2.x()-p1.x(); dy = p2.y()-p1.y()
        d  = math.hypot(dx, dy)
        if d < 1: return
        ux = dx/d; uy = dy/d

        # Canonical CW-perp for the pair (smaller_state -> larger_state).
        # We receive 'above' which already encodes fr<to, so:
        #   above=True  means fr IS the canonical (smaller) state -> +CW-perp
        #   above=False means fr is NOT canonical (larger state)  -> -CW-perp
        # But we can't rely on that because skip-edges also call _paint_arc.
        # Simplest correct solution: use a FIXED perpendicular = (0,-1) for above,
        # (0,+1) for below, THEN rotate it to be truly perpendicular to this edge.
        #
        # Actually simplest: project the desired world-space direction onto the
        # plane perpendicular to the edge. For mostly-horizontal edges this is
        # approximately (0, -1) for above and (0, +1) for below.
        #
        # True fix: use the edge's own CW-perp but correct for direction flipping
        # by always using the ABSOLUTE VALUE convention:
        #   compute CW-perp of (|ux|, uy) = (uy, -|ux|) -- always has negative y for rightward
        #   then sign = +1 if above else -1

        # CW-perp using |ux| so sign doesn't flip for reverse edges:
        abs_ux = abs(ux)
        cpx =  uy
        cpy = -abs_ux   # always negative for any horizontal-ish edge -> always "upward"
        # normalise
        clen = math.hypot(cpx, cpy)
        if clen > 0: cpx /= clen; cpy /= clen

        sign = 1 if above else -1
        px = cpx * sign
        py = cpy * sign

        lat = R * 0.42
        sx = p1.x() + ux*R + px*lat;  sy = p1.y() + uy*R + py*lat
        ex = p2.x() - ux*R + px*lat;  ey = p2.y() - uy*R + py*lat
        ctrl_x = (sx+ex)/2 + px*perp
        ctrl_y = (sy+ey)/2 + py*perp

        path = QPainterPath()
        path.moveTo(sx, sy)
        path.quadTo(ctrl_x, ctrl_y, ex, ey)
        p.setPen(QPen(ec, 2)); p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

        adx = ex - ctrl_x; ady = ey - ctrl_y
        ad  = math.hypot(adx, ady)
        if ad > 0:
            self._arrowhead(p, ex, ey, adx/ad, ady/ad, ec)

        lx = 0.25*sx + 0.5*ctrl_x + 0.25*ex + px*12
        ly = 0.25*sy + 0.5*ctrl_y + 0.25*ey + py*12
        self._label(p, lx, ly, label, lc, lb)

    def _paint_loop(self, p, center: QPointF, R, label, ec, lc, lb):
        """Self-loop using cubic Bezier: starts and ends exactly on state boundary."""
        import math as _m
        cx = center.x(); cy = center.y()

        # Start/end on state circle at 60° and 120° (upper-right and upper-left)
        start_rad = _m.radians(60)
        end_rad   = _m.radians(120)
        sx = cx + R * _m.cos(start_rad)
        sy = cy - R * _m.sin(start_rad)   # Qt Y-down: subtract sin
        ex = cx + R * _m.cos(end_rad)
        ey = cy - R * _m.sin(end_rad)

        # Control points arch upward above the state
        h = R * 2.2
        ctrl1x = sx + R * 0.5;  ctrl1y = sy - h
        ctrl2x = ex - R * 0.5;  ctrl2y = ey - h

        path = QPainterPath()
        path.moveTo(sx, sy)
        path.cubicTo(ctrl1x, ctrl1y, ctrl2x, ctrl2y, ex, ey)
        p.setPen(QPen(ec, 2)); p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

        # Arrowhead: tangent at t=1 of cubic Bezier = 3*(P3 - P2)
        tdx = ex - ctrl2x; tdy = ey - ctrl2y
        td  = _m.hypot(tdx, tdy)
        if td > 0:
            self._arrowhead(p, ex, ey, tdx/td, tdy/td, ec, size=8)

        # Label above the arch midpoint
        label_x = cx
        label_y = (ctrl1y + ctrl2y) / 2 - 8
        self._label(p, label_x, label_y, label, lc, lb)

    def _paint_state(self, p, sp: QPointF, state: str, R: float):
        is_acc = state in self.automaton.accept_states
        is_hl  = state in self.highlighted

        # glow
        if is_hl:
            for off in (14, 9, 4):
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(QColor(40, 210, 120, 28)))
                p.drawEllipse(sp, R+off, R+off)

        # fill / border
        if is_hl:
            fill = QColor("#0d3020"); border = QColor("#22dd88"); txt = QColor("#22ff99")
        elif is_acc:
            fill = QColor("#0c1e38"); border = QColor("#4a9eff"); txt = QColor("#9fd0ff")
        else:
            fill = QColor("#111827"); border = QColor("#364560"); txt = QColor("#c9d8f0")

        p.setBrush(QBrush(fill))
        p.setPen(QPen(border, 2.2))
        p.drawEllipse(sp, R, R)

        if is_acc:
            p.setPen(QPen(border, 1.5)); p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(sp, R-5, R-5)

        # text — scale font to fit
        n = len(state)
        fs = 11 if n<=3 else (10 if n<=6 else (9 if n<=9 else 8))
        p.setPen(txt)
        p.setFont(QFont("Consolas", fs, QFont.Weight.Bold))
        p.drawText(QRectF(sp.x()-R, sp.y()-R, R*2, R*2),
                   Qt.AlignmentFlag.AlignCenter, state)

    def _arrowhead(self, p, ex, ey, ux, uy, color, size=9):
        """Filled triangle arrowhead at (ex,ey) pointing in direction (ux,uy)."""
        # wings are perpendicular to direction
        wx = -uy * size * 0.45
        wy =  ux * size * 0.45
        tip   = QPointF(ex, ey)
        wing1 = QPointF(ex - ux*size + wx, ey - uy*size + wy)
        wing2 = QPointF(ex - ux*size - wx, ey - uy*size - wy)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(color))
        p.drawPolygon(QPolygonF([tip, wing1, wing2]))

    def _label(self, p, x, y, text, fg, bg):
        """Label with a dark pill background for readability."""
        p.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        fm  = p.fontMetrics()
        tw  = fm.horizontalAdvance(text)
        th  = fm.height()
        pad = 4
        r   = QRectF(x - tw/2 - pad, y - th/2 - 1, tw + pad*2, th + 2)
        p.setPen(Qt.PenStyle.NoPen); p.setBrush(QBrush(bg))
        p.drawRoundedRect(r, 4, 4)
        p.setPen(fg)
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)


# ── Main Window ──────────────────────────────────────────────────────────────
DARK = """
QMainWindow, QWidget { background: #0d1117; color: #c9d1d9; }
QTabWidget::pane { border: 1px solid #30363d; border-radius: 6px; background: #161b22; }
QTabBar::tab { background: #161b22; color: #8b949e; padding: 8px 18px; border: 1px solid #30363d; border-bottom: none; border-radius: 4px 4px 0 0; font-size: 13px; min-width: 90px; }
QTabBar::tab:selected { background: #1f2937; color: #e0e8ff; border-bottom: 2px solid #4a9eff; }
QTabBar::tab:hover { background: #1a2030; color: #c9d1d9; }
QPushButton { background: #1f2937; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 7px 16px; font-size: 13px; font-family: Consolas; }
QPushButton:hover { background: #243040; border-color: #4a9eff; color: #e0e8ff; }
QPushButton:pressed { background: #182030; }
QPushButton#primary { background: #1a3a5c; border-color: #4a9eff; color: #a0cfff; font-weight: bold; }
QPushButton#primary:hover { background: #1e4570; }
QPushButton#success { background: #0f2a1e; border-color: #22cc88; color: #22ff88; }
QPushButton#success:hover { background: #143520; }
QPushButton#danger { background: #2a1010; border-color: #cc4444; color: #ff8888; }
QPushButton#danger:hover { background: #351515; }
QLineEdit, QTextEdit, QComboBox { background: #161b22; border: 1px solid #30363d; border-radius: 6px; color: #c9d1d9; padding: 6px 10px; font-family: Consolas; font-size: 13px; selection-background-color: #1f4060; }
QLineEdit:focus, QTextEdit:focus { border-color: #4a9eff; }
QGroupBox { border: 1px solid #30363d; border-radius: 8px; margin-top: 12px; padding-top: 8px; font-size: 13px; color: #8b949e; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; color: #8b949e; font-size: 12px; }
QTableWidget { background: #161b22; border: 1px solid #30363d; border-radius: 6px; gridline-color: #21262d; color: #c9d1d9; font-family: Consolas; font-size: 12px; }
QTableWidget::item:selected { background: #1f4060; }
QHeaderView::section { background: #1f2937; color: #8b949e; border: none; border-right: 1px solid #30363d; border-bottom: 1px solid #30363d; padding: 5px 8px; font-size: 12px; }
QScrollBar:vertical { background: #0d1117; width: 8px; border-radius: 4px; }
QScrollBar::handle:vertical { background: #30363d; border-radius: 4px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #0d1117; height: 8px; border-radius: 4px; }
QScrollBar::handle:horizontal { background: #30363d; border-radius: 4px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QLabel#title { font-size: 20px; font-weight: bold; color: #e0e8ff; font-family: Consolas; }
QLabel#subtitle { font-size: 11px; color: #4a9eff; font-family: Consolas; }
QLabel#badge_nfa { background: #1a2a3a; color: #4a9eff; border: 1px solid #4a9eff; border-radius: 10px; padding: 2px 10px; font-size: 11px; font-family: Consolas; }
QLabel#badge_dfa { background: #1a3a2a; color: #22cc88; border: 1px solid #22cc88; border-radius: 10px; padding: 2px 10px; font-size: 11px; font-family: Consolas; }
QListWidget { background: #161b22; border: 1px solid #30363d; border-radius: 6px; color: #c9d1d9; font-family: Consolas; font-size: 12px; }
QListWidget::item:selected { background: #1f4060; color: #a0cfff; }
QListWidget::item:hover { background: #1a2030; }
QFrame#divider { background: #30363d; }
QSplitter::handle { background: #21262d; }
"""

class LogPanel(QTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(QFont("Consolas", 12))
        self.setStyleSheet("background: #0a0e14; border: 1px solid #21262d; border-radius: 6px; color: #c9d1d9; padding: 8px;")

    def log(self, msg, color="#c9d1d9"):
        self.append(f'<span style="color:{color};font-family:Consolas;font-size:12px;">{msg}</span>')
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

    def log_ok(self, msg): self.log(f"✅ {msg}", "#22cc88")
    def log_err(self, msg): self.log(f"❌ {msg}", "#ff6b6b")
    def log_info(self, msg): self.log(f"ℹ  {msg}", "#4a9eff")
    def log_step(self, msg): self.log(f"   {msg}", "#a0cfff")
    def log_title(self, msg): self.log(f"<b>{msg}</b>", "#e0e8ff")
    def separator(self): self.log("─"*52, "#30363d")


class BuildTab(QWidget):
    automaton_built = pyqtSignal(object)

    def __init__(self, log: LogPanel, parent=None):
        super().__init__(parent)
        self.log = log
        layout = QVBoxLayout(self); layout.setSpacing(12); layout.setContentsMargins(12,12,12,12)

        # Header
        hdr = QHBoxLayout()
        t = QLabel("Build Automaton"); t.setObjectName("title"); hdr.addWidget(t)
        hdr.addStretch()
        layout.addLayout(hdr)

        # Name + type row
        row1 = QHBoxLayout()
        g1 = QGroupBox("Name"); v1 = QVBoxLayout(g1)
        self.name_edit = QLineEdit("M"); v1.addWidget(self.name_edit); row1.addWidget(g1)
        g2 = QGroupBox("Type"); v2 = QVBoxLayout(g2)
        self.type_combo = QComboBox(); self.type_combo.addItems(["DFA","NFA"]); v2.addWidget(self.type_combo); row1.addWidget(g2)
        layout.addLayout(row1)

        # States / Alphabet / Start / Accept
        grid = QGridLayout(); grid.setSpacing(8)

        g3 = QGroupBox("States (comma-separated)"); v3 = QVBoxLayout(g3)
        self.states_edit = QLineEdit("q0, q1, q2"); v3.addWidget(self.states_edit); grid.addWidget(g3, 0, 0)

        g4 = QGroupBox("Alphabet (comma-separated)"); v4 = QVBoxLayout(g4)
        self.alpha_edit = QLineEdit("a, b"); v4.addWidget(self.alpha_edit); grid.addWidget(g4, 0, 1)

        g5 = QGroupBox("Start State"); v5 = QVBoxLayout(g5)
        self.start_edit = QLineEdit("q0"); v5.addWidget(self.start_edit); grid.addWidget(g5, 1, 0)

        g6 = QGroupBox("Accept States (comma-separated)"); v6 = QVBoxLayout(g6)
        self.accept_edit = QLineEdit("q2"); v6.addWidget(self.accept_edit); grid.addWidget(g6, 1, 1)

        layout.addLayout(grid)

        # Transitions
        g7 = QGroupBox("Transitions   (one per line:  from_state  symbol  to_state  e.g.  q0 a q1)")
        v7 = QVBoxLayout(g7)
        self.trans_edit = QTextEdit()
        self.trans_edit.setPlaceholderText("q0 a q1\nq0 b q0\nq1 a q1\nq1 b q2\nq2 a q1\nq2 b q0")
        self.trans_edit.setMaximumHeight(130)
        v7.addWidget(self.trans_edit)
        layout.addWidget(g7)

        # Buttons
        brow = QHBoxLayout()
        btn_build = QPushButton("⚙  Build"); btn_build.setObjectName("primary"); btn_build.clicked.connect(self.build)
        btn_demo_dfa = QPushButton("▶  Load Demo DFA"); btn_demo_dfa.clicked.connect(self.load_demo_dfa)
        btn_demo_nfa = QPushButton("▶  Load Demo NFA"); btn_demo_nfa.clicked.connect(self.load_demo_nfa)
        btn_clear = QPushButton("✕  Clear"); btn_clear.setObjectName("danger"); btn_clear.clicked.connect(self.clear)
        brow.addWidget(btn_build); brow.addWidget(btn_demo_dfa); brow.addWidget(btn_demo_nfa); brow.addStretch(); brow.addWidget(btn_clear)
        layout.addLayout(brow)
        layout.addStretch()

    def build(self):
        try:
            m = Automaton(self.name_edit.text().strip() or "M")

            # Declared states and alphabet
            declared_states = set()
            for s in self.states_edit.text().split(","):
                s = s.strip()
                if s: declared_states.add(s); m.states.add(s)
            for a in self.alpha_edit.text().split(","):
                sym = a.strip()
                if sym: m.alphabet.add(sym)
            m.start_state = self.start_edit.text().strip()
            for s in self.accept_edit.text().split(","):
                s = s.strip()
                if s: m.accept_states.add(s)

            # Robust transition parsing — split on ANY whitespace, groups of 3.
            # Works whether input is newline-separated, space-separated, or flat-pasted.
            tokens = self.trans_edit.toPlainText().split()
            i = 0; parsed = 0; warnings = []
            while i + 2 < len(tokens):
                fr, sym, to = tokens[i], tokens[i+1], tokens[i+2]
                # Warn about states not in the declared list
                for st in (fr, to):
                    if declared_states and st not in declared_states:
                        warnings.append(f"State '{st}' in transitions not in States field")
                m.add_transition(fr, sym, to)
                parsed += 1; i += 3

            # Warn about leftover tokens (not a multiple of 3)
            leftover = len(tokens) - i
            if leftover > 0:
                warnings.append(f"{leftover} extra token(s) ignored: {tokens[i:]}")

            if self.type_combo.currentText() == "NFA": m.is_nfa = True
            self.log.separator()
            self.log.log_ok(f"Built {m.kind()} '{m.name}' — {len(declared_states)} states, "
                            f"alphabet: {sorted(m.alphabet)}, {parsed} transitions")
            for w in warnings:
                self.log.log(f"  ⚠  {w}", "#ffaa44")
            self.automaton_built.emit(m)
        except Exception as e:
            self.log.log_err(str(e))

    def load_demo_dfa(self):
        self.name_edit.setText("demo_DFA"); self.type_combo.setCurrentText("DFA")
        self.states_edit.setText("q0, q1, q2"); self.alpha_edit.setText("a, b")
        self.start_edit.setText("q0"); self.accept_edit.setText("q2")
        self.trans_edit.setPlainText("q0 a q1\nq0 b q0\nq1 a q1\nq1 b q2\nq2 a q1\nq2 b q0")
        self.log.log_info("Demo DFA loaded — accepts strings over {a,b} ending in 'ab'")

    def load_demo_nfa(self):
        self.name_edit.setText("demo_NFA"); self.type_combo.setCurrentText("NFA")
        self.states_edit.setText("p0, p1, p2"); self.alpha_edit.setText("0, 1")
        self.start_edit.setText("p0"); self.accept_edit.setText("p2")
        self.trans_edit.setPlainText("p0 0 p0\np0 1 p0\np0 0 p1\np1 1 p2\np2 0 p2\np2 1 p2")
        self.log.log_info("Demo NFA loaded — accepts strings over {0,1} containing substring '01'")

    def clear(self):
        self.name_edit.setText("M")
        self.states_edit.clear(); self.alpha_edit.clear()
        self.start_edit.clear(); self.accept_edit.clear()
        self.trans_edit.clear()
        self.type_combo.setCurrentText("DFA")
        self.log.log_info("Form cleared — ready for new automaton")


class SimulateTab(QWidget):
    def __init__(self, get_automaton, log: LogPanel, canvas: AutomatonCanvas, parent=None):
        super().__init__(parent)
        self.get_automaton = get_automaton
        self.log = log; self.canvas = canvas
        self._steps = []; self._step_idx = 0; self._step_states = []
        layout = QVBoxLayout(self); layout.setSpacing(10); layout.setContentsMargins(12,12,12,12)

        t = QLabel("Simulate String"); t.setObjectName("title"); layout.addWidget(t)

        inp_row = QHBoxLayout()
        g = QGroupBox("Input String"); v = QHBoxLayout(g)
        self.str_edit = QLineEdit(); self.str_edit.setPlaceholderText("e.g.  aab  or  101")
        self.str_edit.returnPressed.connect(self.simulate)
        v.addWidget(self.str_edit)
        inp_row.addWidget(g, 1)
        layout.addLayout(inp_row)

        btn_row = QHBoxLayout()
        btn_run = QPushButton("▶  Run"); btn_run.setObjectName("primary"); btn_run.clicked.connect(self.simulate)
        btn_prev = QPushButton("◀  Prev Step"); btn_prev.clicked.connect(self.prev_step)
        btn_next = QPushButton("Next Step  ▶"); btn_next.clicked.connect(self.next_step)
        btn_reset = QPushButton("↺  Reset"); btn_reset.clicked.connect(self.reset_steps)
        btn_row.addWidget(btn_run); btn_row.addWidget(btn_prev); btn_row.addWidget(btn_next); btn_row.addWidget(btn_reset)
        layout.addLayout(btn_row)

        # Batch
        g2 = QGroupBox("Batch Test (one string per line)")
        v2 = QVBoxLayout(g2)
        self.batch_edit = QTextEdit(); self.batch_edit.setPlaceholderText("ab\naab\nba\nb\n")
        self.batch_edit.setMaximumHeight(100)
        v2.addWidget(self.batch_edit)
        btn_batch = QPushButton("▶  Test All"); btn_batch.clicked.connect(self.batch_test)
        v2.addWidget(btn_batch)
        layout.addWidget(g2)

        # Gen strings
        g3 = QGroupBox("Generate Accepted Strings")
        v3 = QHBoxLayout(g3)
        v3.addWidget(QLabel("Max length:"))
        self.maxlen_edit = QLineEdit("6"); self.maxlen_edit.setMaximumWidth(60)
        v3.addWidget(self.maxlen_edit)
        v3.addWidget(QLabel("Count:"))
        self.count_edit = QLineEdit("15"); self.count_edit.setMaximumWidth(60)
        v3.addWidget(self.count_edit)
        btn_gen = QPushButton("Generate"); btn_gen.clicked.connect(self.generate)
        v3.addWidget(btn_gen); v3.addStretch()
        layout.addWidget(g3)
        layout.addStretch()

    def simulate(self):
        m = self.get_automaton()
        if not m: self.log.log_err("No automaton loaded."); return
        s = self.str_edit.text()
        self.log.separator(); self.log.log_title(f"Simulating '{s}' on {m.kind()} '{m.name}'")
        accepted, steps = m.simulate(s)
        self._steps = steps; self._step_idx = 0; self._step_states = []
        for step in steps:
            kind = step[0]
            if kind == "start":
                self.log.log_step(f"Start: {set(step[1])}")
                self._step_states.append(step[1])
            elif kind == "step":
                marker = " ✓" if step[3] else ""
                self.log.log_step(f"Read '{step[2]}' → {step[1]}{marker}")
                self._step_states.append(step[1])
            elif kind == "dead":
                self.log.log_err(f"Dead state on '{step[2]}'")
                self._step_states.append(set())
            elif kind == "error":
                self.log.log_err(step[2])
                self._step_states.append(set())
            elif kind == "result":
                if "accepted" in step[2]: self.log.log_ok("ACCEPTED")
                else: self.log.log_err("REJECTED")
        if self._step_states: self.canvas.highlight(self._step_states[0])

    def next_step(self):
        if self._step_idx < len(self._step_states)-1:
            self._step_idx += 1
            self.canvas.highlight(self._step_states[self._step_idx])

    def prev_step(self):
        if self._step_idx > 0:
            self._step_idx -= 1
            self.canvas.highlight(self._step_states[self._step_idx])

    def reset_steps(self):
        self._step_idx = 0; self.canvas.highlight(set())

    def batch_test(self):
        m = self.get_automaton()
        if not m: self.log.log_err("No automaton loaded."); return
        strings = [s.strip() for s in self.batch_edit.toPlainText().strip().split("\n") if s.strip()]
        self.log.separator(); self.log.log_title("Batch Test")
        for s in strings:
            accepted, _ = m.simulate(s, verbose=False)
            verdict = "✅ ACCEPT" if accepted else "❌ REJECT"
            color = "#22cc88" if accepted else "#ff6b6b"
            self.log.log(f"   {repr(s):<20}  {verdict}", color)

    def generate(self):
        m = self.get_automaton()
        if not m: self.log.log_err("No automaton loaded."); return
        if m.is_nfa:
            self.log.log_info("Converting NFA→DFA for generation...")
            m, _ = nfa_to_dfa(m)
        try:
            ml = int(self.maxlen_edit.text()); cnt = int(self.count_edit.text())
        except: ml, cnt = 6, 15
        strings = gen_strings(m, ml, cnt)
        self.log.separator(); self.log.log_title("Accepted Strings")
        if strings:
            for s in strings: self.log.log_step(f"  '{s}'  (len={len(s) if s != 'ε' else 0})")
        else: self.log.log_err("None found within length limit.")


class AlgorithmsTab(QWidget):
    automaton_produced = pyqtSignal(object)

    def __init__(self, get_automaton, log: LogPanel, parent=None):
        super().__init__(parent)
        self.get_automaton = get_automaton; self.log = log

        # Scrollable layout so all groups are visible
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea{border:none;background:transparent;}")
        inner = QWidget(); inner.setStyleSheet("background:transparent;")
        layout = QVBoxLayout(inner); layout.setSpacing(10); layout.setContentsMargins(12,8,12,12)

        t = QLabel("Algorithms"); t.setObjectName("title"); layout.addWidget(t)

        # ── NFA→DFA Method 1: Subset Construction ────────────────────────────
        g1 = QGroupBox("Method 1 — NFA → DFA  (Subset Construction)")
        v1 = QVBoxLayout(g1)
        v1.addWidget(QLabel("BFS over powerset of NFA states. Each DFA state = a SET of NFA states."))
        b1 = QPushButton("⚙  Convert  (Subset Construction)"); b1.setObjectName("primary")
        b1.clicked.connect(self.convert_subset)
        v1.addWidget(b1); layout.addWidget(g1)

        # ── NFA→DFA Method 2: Table Filling ──────────────────────────────────
        g2 = QGroupBox("Method 2 — NFA → DFA  (Table Filling)")
        v2 = QVBoxLayout(g2)
        v2.addWidget(QLabel("Builds a transition TABLE row by row. Each row = one reachable state set."))
        b2 = QPushButton("⚙  Convert  (Table Filling)"); b2.setObjectName("primary")
        b2.clicked.connect(self.convert_table)
        v2.addWidget(b2); layout.addWidget(g2)

        # ── NFA→DFA Method 3: State Merging ──────────────────────────────────
        g3 = QGroupBox("Method 3 — NFA → DFA  (State Merging)")
        v3 = QVBoxLayout(g3)
        v3.addWidget(QLabel("Resolves ε-closures then merges non-deterministic target states step by step."))
        b3 = QPushButton("⚙  Convert  (State Merging)"); b3.setObjectName("primary")
        b3.clicked.connect(self.convert_merge)
        v3.addWidget(b3); layout.addWidget(g3)

        # ── Compare all 3 methods ─────────────────────────────────────────────
        g_cmp = QGroupBox("Compare All 3 Methods")
        v_cmp = QVBoxLayout(g_cmp)
        v_cmp.addWidget(QLabel("Run all 3 methods on the current NFA and compare their outputs."))
        b_cmp = QPushButton("⚙  Run All 3 & Compare"); b_cmp.setObjectName("primary")
        b_cmp.clicked.connect(self.compare_all)
        v_cmp.addWidget(b_cmp); layout.addWidget(g_cmp)

        # ── Minimize DFA ──────────────────────────────────────────────────────
        g4 = QGroupBox("Minimize DFA  (Table-Filling / Myhill-Nerode)")
        v4 = QVBoxLayout(g4)
        v4.addWidget(QLabel("Merges indistinguishable states to produce the minimum equivalent DFA."))
        b4 = QPushButton("⚙  Minimize DFA"); b4.setObjectName("primary")
        b4.clicked.connect(self.do_minimize)
        v4.addWidget(b4); layout.addWidget(g4)

        # ── Regex→NFA ─────────────────────────────────────────────────────────
        g5 = QGroupBox("Regex → NFA  (Thompson's Construction)")
        v5 = QVBoxLayout(g5)
        rrow = QHBoxLayout()
        self.regex_edit = QLineEdit()
        self.regex_edit.setPlaceholderText("e.g.  a(b|c)*  or  (0|1)*01  or  (ab)+")
        rrow.addWidget(self.regex_edit)
        b5 = QPushButton("⚙  Build NFA"); b5.setObjectName("primary")
        b5.clicked.connect(self.do_regex)
        rrow.addWidget(b5)
        v5.addLayout(rrow)
        v5.addWidget(QLabel("Supports:  literals   |   ( )  grouping   *  Kleene   +  one-or-more   ?  optional"))
        layout.addWidget(g5)

        layout.addStretch()
        scroll.setWidget(inner)
        outer = QVBoxLayout(self); outer.setContentsMargins(0,0,0,0)
        outer.addWidget(scroll)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _get_nfa(self):
        m = self.get_automaton()
        if not m: self.log.log_err("No automaton loaded."); return None
        if not m.is_nfa: self.log.log_err("Current automaton is already a DFA. Load an NFA first."); return None
        return m

    # ── Method 1 ──────────────────────────────────────────────────────────────

    def convert_subset(self):
        m = self._get_nfa()
        if not m: return
        self.log.separator(); self.log.log_title(f"Method 1 — Subset Construction on '{m.name}'")
        dfa, log = nfa_to_dfa(m)
        for line in log: self.log.log_step(line)
        self.log.log_ok(f"DFA '{dfa.name}' — {len(dfa.states)} states, {len(dfa.accept_states)} accept states")
        self.automaton_produced.emit(dfa)

    # ── Method 2 ──────────────────────────────────────────────────────────────

    def convert_table(self):
        m = self._get_nfa()
        if not m: return
        self.log.separator(); self.log.log_title(f"Method 2 — Table Filling on '{m.name}'")
        dfa, log = nfa_to_dfa_table(m)
        self.log.log_info("Transition table built row by row:")
        for line in log: self.log.log_step(line)
        self.log.log_ok(f"DFA '{dfa.name}' — {len(dfa.states)} states, {len(dfa.accept_states)} accept states")
        self.automaton_produced.emit(dfa)

    # ── Method 3 ──────────────────────────────────────────────────────────────

    def convert_merge(self):
        m = self._get_nfa()
        if not m: return
        self.log.separator(); self.log.log_title(f"Method 3 — State Merging on '{m.name}'")
        dfa, log = nfa_to_dfa_merge(m)
        for line in log: self.log.log_step(line)
        self.log.log_ok(f"DFA '{dfa.name}' — {len(dfa.states)} states, {len(dfa.accept_states)} accept states")
        self.automaton_produced.emit(dfa)

    # ── Compare all 3 ─────────────────────────────────────────────────────────

    def compare_all(self):
        m = self._get_nfa()
        if not m: return
        self.log.separator()
        self.log.log_title(f"Comparing all 3 methods on '{m.name}'")

        dfa1, _ = nfa_to_dfa(m)
        dfa2, _ = nfa_to_dfa_table(m)
        dfa3, _ = nfa_to_dfa_merge(m)

        self.log.log_info("Results:")
        self.log.log_step(f"  Method 1 (Subset Construction) : {len(dfa1.states):>3} states  "
                          f"accept={sorted(dfa1.accept_states)}")
        self.log.log_step(f"  Method 2 (Table Filling)       : {len(dfa2.states):>3} states  "
                          f"accept={sorted(dfa2.accept_states)}")
        self.log.log_step(f"  Method 3 (State Merging)       : {len(dfa3.states):>3} states  "
                          f"accept={sorted(dfa3.accept_states)}")

        same = (len(dfa1.states) == len(dfa2.states) == len(dfa3.states))
        if same:
            self.log.log_ok("All 3 methods produced the same number of states ✓")
        else:
            self.log.log(f"  ⚠ State counts differ (naming differences are expected)", "#ffaa44")

        self.log.log_info("Loaded: Method 1 result (Subset Construction)")
        self.automaton_produced.emit(dfa1)

    # ── Minimize ──────────────────────────────────────────────────────────────

    def do_minimize(self):
        m = self.get_automaton()
        if not m: self.log.log_err("No automaton loaded."); return
        if m.is_nfa: self.log.log_err("Convert NFA → DFA first (use any method above)."); return
        self.log.separator(); self.log.log_title(f"Minimizing DFA '{m.name}'")
        min_m, log = minimize_dfa(m)
        for line in log: self.log.log_step(line)
        self.log.log_ok(f"Minimized DFA '{min_m.name}' — {len(min_m.states)} states")
        self.automaton_produced.emit(min_m)

    # ── Regex → NFA ───────────────────────────────────────────────────────────

    def do_regex(self):
        pattern = self.regex_edit.text().strip()
        if not pattern: self.log.log_err("Enter a regex pattern."); return
        try:
            self.log.separator(); self.log.log_title(f"Regex → NFA  pattern: '{pattern}'")
            nfa = regex_to_nfa(pattern)
            self.log.log_ok(f"NFA '{nfa.name}' built — {len(nfa.states)} states")
            self.log.log_info("Tip: use 'Convert' above to turn this NFA into a DFA")
            self.automaton_produced.emit(nfa)
        except Exception as e:
            self.log.log_err(f"Parse error: {e}")


class TableTab(QWidget):
    def __init__(self, get_automaton, log: LogPanel, parent=None):
        super().__init__(parent)
        self.get_automaton = get_automaton; self.log = log
        layout = QVBoxLayout(self); layout.setSpacing(10); layout.setContentsMargins(12,12,12,12)
        t = QLabel("Transition Table"); t.setObjectName("title"); layout.addWidget(t)
        btn_row = QHBoxLayout()
        btn_show = QPushButton("⊞  Show Table"); btn_show.setObjectName("primary"); btn_show.clicked.connect(self.show_table)
        btn_row.addWidget(btn_show); btn_row.addStretch(); layout.addLayout(btn_row)
        self.table = QTableWidget(); layout.addWidget(self.table)

    def show_table(self):
        m = self.get_automaton()
        if not m: self.log.log_err("No automaton."); return
        symbols, rows = m.get_transition_table()
        self.table.clear()
        self.table.setColumnCount(len(symbols)+1)
        self.table.setRowCount(len(rows))
        headers = ["State"] + symbols
        self.table.setHorizontalHeaderLabels(headers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for r_idx, (state, cells) in enumerate(rows):
            prefix = ""
            if state == m.start_state: prefix += "→"
            if state in m.accept_states: prefix += "*"
            label = prefix + state
            item = QTableWidgetItem(label)
            item.setForeground(QColor("#22cc88" if state in m.accept_states else "#a0cfff"))
            item.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
            self.table.setItem(r_idx, 0, item)
            for c_idx, cell in enumerate(cells):
                ci = QTableWidgetItem(cell)
                ci.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                ci.setFont(QFont("Consolas", 11))
                if cell == "∅": ci.setForeground(QColor("#444"))
                self.table.setItem(r_idx, c_idx+1, ci)
        self.log.log_ok(f"Table for {m.kind()} '{m.name}' — {len(rows)} states × {len(symbols)} symbols")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Automata Simulator  •  Muhammad Irteza & Muhammad Yousuf")
        self.setMinimumSize(1200, 750)
        self.current_automaton: Optional[Automaton] = None
        self.setStyleSheet(DARK)
        self._build_ui()
        self._load_default()

    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        root = QVBoxLayout(central); root.setContentsMargins(0,0,0,0); root.setSpacing(0)

        # ── Top bar ──
        topbar = QWidget(); topbar.setFixedHeight(52)
        topbar.setStyleSheet("background:#0a0e14; border-bottom:1px solid #21262d;")
        tbl = QHBoxLayout(topbar); tbl.setContentsMargins(16,0,16,0)
        logo = QLabel("⬡  AUTOMATA SIMULATOR"); logo.setObjectName("title")
        logo.setStyleSheet("font-size:15px; font-weight:bold; color:#4a9eff; letter-spacing:2px; font-family:Consolas;")
        tbl.addWidget(logo)
        tbl.addStretch()
        self.badge = QLabel("No Automaton"); self.badge.setObjectName("badge_dfa")
        tbl.addWidget(self.badge)
        btn_save = QPushButton("💾  Save"); btn_save.clicked.connect(self.save_automaton)
        btn_load = QPushButton("📂  Load"); btn_load.clicked.connect(self.load_automaton)
        btn_export = QPushButton("🖼  Export PNG"); btn_export.clicked.connect(self.export_png)
        tbl.addWidget(btn_save); tbl.addWidget(btn_load); tbl.addWidget(btn_export)
        root.addWidget(topbar)

        # ── Main splitter ──
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(2)

        # Left: canvas + automaton list
        left_panel = QWidget(); left_panel.setStyleSheet("background:#0d1117;")
        lv = QVBoxLayout(left_panel); lv.setContentsMargins(8,8,8,8); lv.setSpacing(6)

        # Canvas
        canvas_frame = QFrame(); canvas_frame.setStyleSheet("border:1px solid #21262d; border-radius:8px; background:#0d1117;")
        cfv = QVBoxLayout(canvas_frame); cfv.setContentsMargins(0,0,0,0)
        self.canvas = AutomatonCanvas(); cfv.addWidget(self.canvas)
        lv.addWidget(canvas_frame, 3)

        # Automaton list
        al = QLabel("Loaded Automata"); al.setStyleSheet("color:#8b949e;font-size:11px;font-family:Consolas;padding:2px 4px;")
        lv.addWidget(al)
        self.automaton_list = QListWidget(); self.automaton_list.setMaximumHeight(130)
        self.automaton_list.itemClicked.connect(self._on_list_select)
        lv.addWidget(self.automaton_list)
        splitter.addWidget(left_panel)

        # Right: tabs + log
        right_panel = QWidget(); right_panel.setStyleSheet("background:#0d1117;")
        rv = QVBoxLayout(right_panel); rv.setContentsMargins(4,8,8,8); rv.setSpacing(6)

        self.log = LogPanel()
        self.tabs = QTabWidget()
        self.build_tab = BuildTab(self.log)
        self.sim_tab = SimulateTab(self._get_automaton, self.log, self.canvas)
        self.algo_tab = AlgorithmsTab(self._get_automaton, self.log)
        self.table_tab = TableTab(self._get_automaton, self.log)
        self.tabs.addTab(self.build_tab, "  Build  ")
        self.tabs.addTab(self.sim_tab,   "  Simulate  ")
        self.tabs.addTab(self.algo_tab,  "  Algorithms  ")
        self.tabs.addTab(self.table_tab, "  Table  ")

        self.build_tab.automaton_built.connect(self._on_new_automaton)
        self.algo_tab.automaton_produced.connect(self._on_new_automaton)

        rv.addWidget(self.tabs, 3)

        log_lbl = QLabel("Output Log"); log_lbl.setStyleSheet("color:#8b949e;font-size:11px;font-family:Consolas;padding:2px 4px;")
        rv.addWidget(log_lbl)
        rv.addWidget(self.log, 2)
        splitter.addWidget(right_panel)

        splitter.setSizes([520, 680])
        root.addWidget(splitter, 1)

    def _get_automaton(self): return self.current_automaton

    def _on_new_automaton(self, m: Automaton):
        self.current_automaton = m
        self.canvas.set_automaton(m)
        kind = m.kind()
        self.badge.setObjectName("badge_nfa" if kind=="NFA" else "badge_dfa")
        self.badge.setText(f"{kind}  '{m.name}'  ({len(m.states)} states)")
        self.badge.setStyleSheet("")  # force refresh
        if kind == "NFA":
            self.badge.setStyleSheet("background:#1a2a3a;color:#4a9eff;border:1px solid #4a9eff;border-radius:10px;padding:2px 10px;font-size:11px;font-family:Consolas;")
        else:
            self.badge.setStyleSheet("background:#1a3a2a;color:#22cc88;border:1px solid #22cc88;border-radius:10px;padding:2px 10px;font-size:11px;font-family:Consolas;")
        # Update list
        items = [self.automaton_list.item(i).text() for i in range(self.automaton_list.count())]
        label = f"{kind}  {m.name}"
        if label not in items:
            self.automaton_list.addItem(label)
        self.automaton_list.setCurrentRow(self.automaton_list.count()-1)
        if not hasattr(self, '_automata_store'): self._automata_store = {}
        self._automata_store[m.name] = m

    def _on_list_select(self, item):
        if not hasattr(self, '_automata_store'): return
        name = item.text().split()[-1]
        if name in self._automata_store:
            m = self._automata_store[name]
            self.current_automaton = m
            self.canvas.set_automaton(m)
            self.log.log_info(f"Switched to '{m.name}' ({m.kind()})")

    def save_automaton(self):
        if not self.current_automaton: self.log.log_err("No automaton to save."); return
        path, _ = QFileDialog.getSaveFileName(self, "Save Automaton", f"{self.current_automaton.name}.json", "JSON (*.json)")
        if path:
            with open(path, "w") as f: json.dump(self.current_automaton.to_dict(), f, indent=2)
            self.log.log_ok(f"Saved to {path}")

    def load_automaton(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Automaton", "", "JSON (*.json)")
        if path:
            try:
                with open(path) as f: d = json.load(f)
                m = Automaton.from_dict(d)
                self._on_new_automaton(m)
                self.log.log_ok(f"Loaded '{m.name}' from {path}")
            except Exception as e:
                self.log.log_err(f"Load failed: {e}")

    def export_png(self):
        if not self.current_automaton: self.log.log_err("No automaton."); return
        try:
            import graphviz as gv
            path, _ = QFileDialog.getSaveFileName(self, "Export PNG", f"{self.current_automaton.name}.png", "PNG (*.png)")
            if not path: return
            base = path.replace(".png","")
            m = self.current_automaton
            dot = gv.Digraph(name=m.name, format="png")
            dot.attr(rankdir="LR", bgcolor="#0d1117")
            dot.attr("node", shape="circle", fontname="Courier", fontcolor="#c9d1d9", color="#3a4a6a", style="filled", fillcolor="#161d2e")
            dot.node("__s__", shape="none", label="")
            dot.edge("__s__", m.start_state or "", color="#22cc88")
            for state in sorted(m.states):
                shape = "doublecircle" if state in m.accept_states else "circle"
                color = "#4a9eff" if state in m.accept_states else "#3a4a6a"
                fill = "#1a2a4a" if state in m.accept_states else "#161d2e"
                dot.node(state, shape=shape, color=color, fillcolor=fill)
            em = defaultdict(list)
            for fr, sm in m.transitions.items():
                for sym, ts in sm.items():
                    for to in ts: em[(fr,to)].append(sym)
            for (fr,to), syms in em.items():
                dot.edge(fr, to, label=",".join(sorted(syms)), color="#4a9eff", fontcolor="#a0cfff", fontname="Courier")
            dot.render(base, cleanup=True)
            self.log.log_ok(f"Exported to {path}")
        except ImportError:
            self.log.log_err("graphviz not installed. Run: pip install graphviz")
        except Exception as e:
            self.log.log_err(str(e))

    def _load_default(self):
        self.build_tab.load_demo_dfa()
        self.build_tab.build()
        self.log.log_info("Welcome! Build or load an automaton, then simulate strings.")


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Automata Simulator")
    w = MainWindow()
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()