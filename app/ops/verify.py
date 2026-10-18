"""Off-box verification of the shipped audit history.

For every epoch and table: shipped rows must cover rowids 1..N without gaps (overlapping batches must agree), the
recomputed hash chain must match every row's stored ``chain_hash``, and every anchor must agree with the chain at its
row count, with row counts never decreasing. Optionally the live gateway's chain (``/audit/heads?at=``) must extend
the shipped one: a VM-side rewrite — even one that recomputes the whole chain — diverges from the immutable copy.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.gateway.store import GENESIS, TABLES, chain_step
from app.ops.objectstore import ObjectStore

LiveHeads = Callable[[str | None], dict[str, Any]]


@dataclass
class VerifyResult:
    ok: bool
    problems: list[str] = field(default_factory=list)
    epochs: dict[str, dict[str, int]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    live_epoch: str | None = None


def _epochs(store: ObjectStore) -> list[str]:
    names = store.list("audit/") + store.list("anchors/")
    return sorted({n.split("/")[1] for n in names if n.count("/") >= 2})


def _table_chain(store: ObjectStore, epoch: str, table: str, problems: list[str]) -> list[str]:
    """Hashes after rows 1..N (index i = after row i+1), as far as the shipped rows are contiguous and valid."""
    rows: dict[int, dict[str, Any]] = {}
    for name in store.list(f"audit/{epoch}/{table}/"):
        try:
            batch = [json.loads(line) for line in store.get(name).decode().splitlines() if line.strip()]
        except ValueError:
            problems.append(f"{epoch}/{table}: unreadable object {name}")
            continue
        for row in batch:
            rid = row.get("rowid")
            if not isinstance(rid, int):
                problems.append(f"{epoch}/{table}: row without rowid in {name}")
                continue
            if rid in rows and rows[rid] != row:
                problems.append(f"{epoch}/{table} rowid {rid}: conflicting copies")
            rows.setdefault(rid, row)
    hashes: list[str] = []
    prev = GENESIS
    expected = 1
    for rid in sorted(rows):
        if rid != expected:
            problems.append(f"{epoch}/{table}: gap in shipped rows before rowid {rid} (expected {expected})")
            break
        row = rows[rid]
        try:
            prev = chain_step(table, prev, row)
        except (KeyError, TypeError, AttributeError):
            problems.append(f"{epoch}/{table} rowid {rid}: malformed row")
            break
        if prev != row.get("chain_hash"):
            problems.append(f"{epoch}/{table} rowid {rid}: chain mismatch (row edited, reordered or forged)")
            break
        hashes.append(prev)
        expected += 1
    return hashes


def shipped_chains(store: ObjectStore, epoch: str) -> dict[str, list[str]]:
    """Per table, the chain hashes after rows 1..N of the shipped copy of ``epoch`` (as far as it verifies)."""
    problems: list[str] = []
    return {t: _table_chain(store, epoch, t, problems) for t in TABLES}


def _hash_at(hashes: list[str], rows: int) -> str | None:
    if rows == 0:
        return GENESIS
    return hashes[rows - 1] if rows <= len(hashes) else None


def verify_offbox(store: ObjectStore, live_heads: LiveHeads | None = None,
                  skip_epochs: set[str] | None = None) -> VerifyResult:
    """``skip_epochs``: epochs already verified and closed (their objects are immutable) — not re-read."""
    result = VerifyResult(ok=True)
    chains: dict[str, dict[str, list[str]]] = {}
    for epoch in _epochs(store):
        if skip_epochs and epoch in skip_epochs:
            continue
        chains[epoch] = {t: _table_chain(store, epoch, t, result.problems) for t in TABLES}
        result.epochs[epoch] = {t: len(h) for t, h in chains[epoch].items()}
        highest = {t: 0 for t in TABLES}
        for name in store.list(f"anchors/{epoch}/"):
            try:
                anchor = json.loads(store.get(name))
                tables = anchor["tables"]
            except (ValueError, KeyError, TypeError):
                result.problems.append(f"anchor {name}: unreadable")
                continue
            for t in TABLES:
                head = tables.get(t) or {}
                rows, chain = head.get("rows"), head.get("chain_hash")
                if not isinstance(rows, int):
                    result.problems.append(f"anchor {name}: {t} has no row count")
                    continue
                if rows < highest[t]:
                    result.problems.append(f"anchor {name}: {t} row count decreased ({highest[t]} -> {rows})")
                highest[t] = max(highest[t], rows)
                if anchor.get("epoch", epoch) != epoch:
                    result.problems.append(f"anchor {name}: epoch in the body does not match its path")
                    break
                shipped = _hash_at(chains[epoch][t], rows)
                if shipped is not None and shipped != chain:
                    result.problems.append(f"anchor {name}: {t} disagrees with the shipped chain at row {rows}")
        for t in TABLES:
            if highest[t] > len(chains[epoch][t]):
                result.notes.append(f"epoch {epoch}: anchors record {highest[t]} {t} rows, "
                                    f"{highest[t] - len(chains[epoch][t])} never shipped (yet)")
    if live_heads is not None:
        _check_live(live_heads, chains, result)
    result.ok = not result.problems
    return result


def _check_live(live_heads: LiveHeads, chains: dict[str, dict[str, list[str]]], result: VerifyResult) -> None:
    heads = live_heads(None)
    epoch = heads.get("epoch")
    result.live_epoch = epoch
    if epoch not in chains:
        result.notes.append(f"live epoch {epoch} not shipped yet")
        return
    shipped = {t: len(chains[epoch][t]) for t in TABLES}
    at = live_heads(",".join(f"{t}:{n}" for t, n in shipped.items())).get("at", {})
    for t in TABLES:
        live_rows = (heads.get("tables", {}).get(t) or {}).get("rows", 0)
        if live_rows < shipped[t]:
            result.problems.append(f"live {t} has {live_rows} rows, fewer than the {shipped[t]} shipped")
        elif at.get(t) != _hash_at(chains[epoch][t], shipped[t]):
            result.problems.append(f"live chain diverges from the shipped copy in {t} (at row {shipped[t]})")
