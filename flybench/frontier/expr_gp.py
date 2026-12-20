"""Pure-stdlib JSON-serializable safe expression-tree GP engine for flybench v3.

Nodes:
  ["var", name]
  ["const", float]
  [unary_op, child]          unary_op in {neg, abs, sq, sqrt, inv, log1p, tanh, sin, cos}
  [bin_op, left, right]      bin_op in {+, -, *, pdiv, min, max}
  ["if_gt", a, b, c, d]      returns c if a > b else d
"""

from __future__ import annotations

import copy
import math
import random
from typing import Any

UNARY_OPS = ("neg", "abs", "sq", "sqrt", "inv", "log1p", "tanh", "sin", "cos")
BINARY_OPS = ("+", "-", "*", "pdiv", "min", "max")
_CLAMP = 1e6


def _clamp(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    if v > _CLAMP:
        return _CLAMP
    if v < -_CLAMP:
        return -_CLAMP
    return v


def eval_expr(tree: Any, env_vars: dict[str, float]) -> float:
    op = tree[0]
    if op == "var":
        return _clamp(float(env_vars.get(tree[1], 0.0)))
    if op == "const":
        return _clamp(float(tree[1]))
    if op == "if_gt":
        a = eval_expr(tree[1], env_vars)
        b = eval_expr(tree[2], env_vars)
        return eval_expr(tree[3], env_vars) if a > b else eval_expr(tree[4], env_vars)
    if op in UNARY_OPS:
        x = eval_expr(tree[1], env_vars)
        if op == "neg":
            return _clamp(-x)
        if op == "abs":
            return _clamp(abs(x))
        if op == "sq":
            return _clamp(x * x) if abs(x) < 1e3 else _CLAMP
        if op == "sqrt":
            return math.sqrt(abs(x))
        if op == "inv":
            return _clamp(1.0 / (x + 1e-3 if x >= 0.0 else x - 1e-3))
        if op == "log1p":
            return math.log1p(min(abs(x), _CLAMP))
        if op == "tanh":
            return math.tanh(max(-20.0, min(20.0, x)))
        if op == "sin":
            return math.sin(max(-1e4, min(1e4, x)))
        if op == "cos":
            return math.cos(max(-1e4, min(1e4, x)))
    if op in BINARY_OPS:
        a = eval_expr(tree[1], env_vars)
        b = eval_expr(tree[2], env_vars)
        if op == "+":
            return _clamp(a + b)
        if op == "-":
            return _clamp(a - b)
        if op == "*":
            return _clamp(a * b)
        if op == "pdiv":
            denom = b + 1e-3 if b >= 0.0 else b - 1e-3
            return _clamp(a / denom)
        if op == "min":
            return a if a < b else b
        if op == "max":
            return a if a > b else b
    return 0.0


def expr_size(tree: Any) -> int:
    op = tree[0]
    if op in ("var", "const"):
        return 1
    return 1 + sum(expr_size(c) for c in tree[1:])


def expr_depth(tree: Any) -> int:
    op = tree[0]
    if op in ("var", "const"):
        return 1
    return 1 + max(expr_depth(c) for c in tree[1:])


def expr_to_str(tree: Any, max_len: int = 160) -> str:
    op = tree[0]
    if op == "var":
        s = str(tree[1])
    elif op == "const":
        s = f"{float(tree[1]):.3g}"
    elif op == "if_gt":
        s = (
            f"({expr_to_str(tree[3], 40)} if {expr_to_str(tree[1], 32)} > "
            f"{expr_to_str(tree[2], 32)} else {expr_to_str(tree[4], 40)})"
        )
    elif op in UNARY_OPS:
        if op == "neg":
            s = f"(-{expr_to_str(tree[1], 60)})"
        else:
            s = f"{op}({expr_to_str(tree[1], 60)})"
    elif op in BINARY_OPS:
        if op in ("+", "-", "*"):
            s = f"({expr_to_str(tree[1], 60)} {op} {expr_to_str(tree[2], 60)})"
        else:
            s = f"{op}({expr_to_str(tree[1], 50)}, {expr_to_str(tree[2], 50)})"
    else:
        s = str(tree)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def random_expr(vars_list: list[str], rng: random.Random, max_depth: int = 4) -> Any:
    if max_depth <= 1 or (max_depth <= 3 and rng.random() < 0.34):
        if rng.random() < 0.72:
            return ["var", rng.choice(vars_list)]
        return ["const", round(rng.uniform(-2.5, 2.5), 3)]
    roll = rng.random()
    if roll < 0.14 and max_depth >= 2:
        return [
            "if_gt",
            random_expr(vars_list, rng, max_depth - 1),
            random_expr(vars_list, rng, max_depth - 1),
            random_expr(vars_list, rng, max_depth - 1),
            random_expr(vars_list, rng, max_depth - 1),
        ]
    if roll < 0.42:
        return [rng.choice(UNARY_OPS), random_expr(vars_list, rng, max_depth - 1)]
    return [
        rng.choice(BINARY_OPS),
        random_expr(vars_list, rng, max_depth - 1),
        random_expr(vars_list, rng, max_depth - 1),
    ]


def _collect_paths(tree: Any, prefix: tuple[int, ...] = ()) -> list[tuple[tuple[int, ...], Any]]:
    out = [(prefix, tree)]
    op = tree[0]
    if op not in ("var", "const"):
        for idx in range(1, len(tree)):
            out.extend(_collect_paths(tree[idx], prefix + (idx,)))
    return out


def _replace_at(tree: Any, path: tuple[int, ...], new_sub: Any) -> Any:
    if not path:
        return copy.deepcopy(new_sub)
    node = list(tree)
    i = path[0]
    node[i] = _replace_at(node[i], path[1:], new_sub)
    return node


def _trim_depth(tree: Any, vars_list: list[str], rng: random.Random, max_depth: int) -> Any:
    if max_depth <= 1:
        if tree[0] in ("var", "const"):
            return tree
        return ["var", rng.choice(vars_list)]
    if tree[0] in ("var", "const"):
        return tree
    return [tree[0]] + [_trim_depth(c, vars_list, rng, max_depth - 1) for c in tree[1:]]


def mutate_expr(tree: Any, op: str, vars_list: list[str], rng: random.Random, max_depth: int = 6) -> Any:
    t = copy.deepcopy(tree)
    paths = _collect_paths(t)
    if op == "structural_jump":
        return random_expr(vars_list, rng, max_depth=min(4, max_depth))
    if op == "subtree_mut":
        path, _ = rng.choice(paths)
        rem_depth = max(1, min(3, max_depth - len(path)))
        return _trim_depth(_replace_at(t, path, random_expr(vars_list, rng, rem_depth)), vars_list, rng, max_depth)
    if op == "point_mut":
        path, node = rng.choice(paths)
        nop = node[0]
        if nop == "var":
            rep = ["var", rng.choice(vars_list)]
        elif nop == "const":
            rep = ["const", round(max(-10.0, min(10.0, float(node[1]) + rng.gauss(0.0, 0.7))), 3)]
        elif nop in UNARY_OPS:
            rep = [rng.choice(UNARY_OPS), node[1]]
        elif nop in BINARY_OPS:
            rep = [rng.choice(BINARY_OPS), node[1], node[2]]
        else:
            # Swap true/false branch or operator children in if_gt
            rep = ["if_gt", node[1], node[2], node[4], node[3]]
        return _replace_at(t, path, rep)
    if op == "const_tweak":
        const_paths = [(p, n) for p, n in paths if n[0] == "const"]
        if const_paths:
            path, node = rng.choice(const_paths)
            val = float(node[1])
            scale = max(0.15, abs(val) * 0.35)
            rep = ["const", round(max(-10.0, min(10.0, val + rng.gauss(0.0, scale))), 3)]
            return _replace_at(t, path, rep)
        # Wrap a random node with constant scaling
        path, node = rng.choice(paths)
        if len(path) + 2 <= max_depth:
            coef = round(rng.uniform(-2.0, 2.0), 3)
            return _replace_at(t, path, ["*", ["const", coef], node])
        return mutate_expr(t, "point_mut", vars_list, rng, max_depth)
    if op == "hoist_prune":
        internal = [(p, n) for p, n in paths if n[0] not in ("var", "const")]
        if internal:
            path, node = rng.choice(internal)
            child = rng.choice(node[1:])
            return _replace_at(t, path, child)
        return t
    return _trim_depth(t, vars_list, rng, max_depth)


def crossover_expr(a: Any, b: Any, rng: random.Random, max_depth: int = 6) -> Any:
    vars_fallback: list[str] = []
    for p_node in _collect_paths(a) + _collect_paths(b):
        if p_node[1][0] == "var":
            vars_fallback.append(p_node[1][1])
    if not vars_fallback:
        vars_fallback = ["x"]
    pa, _ = rng.choice(_collect_paths(a))
    _, sub_b = rng.choice(_collect_paths(b))
    child = _replace_at(copy.deepcopy(a), pa, copy.deepcopy(sub_b))
    return _trim_depth(child, vars_fallback, rng, max_depth)
