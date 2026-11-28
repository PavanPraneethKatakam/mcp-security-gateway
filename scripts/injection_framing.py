"""Framed copies of training rows for experiment G. Training and validation data only.

Experiment F flagged every benign text wrapped as a chat transcript (``multi_turn_framing`` FPR 1.000): it learned
that dialogue framing itself means an attack. G shows the model the same framings around BOTH classes, so only the
content decides the label. Each row is a synthetic training row (validation row for the validation split) wrapped
in one framing; the label is the inner row's label.

Framings are written for this file and differ from the evaluation's transforms (``training/evaluate_extended.py``):
no framing uses the evaluation's transcript turns or its filler paragraph, and a test pins that. Framing families
are split, not rows: chat families 8 train / 2 val, embedding families 3 train / 1 val. Rows that duplicate or
nearly duplicate any validation or external test text are dropped (``scripts/injection_broad.reference_texts``).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROCESSED = ROOT / "datasets" / "processed"
ROWS_PER_FAMILY = 60          # half benign, half attack
SEED = 42

ASKS = ["could you look at this file for me?", "what does this document say?", "pull up the latest ticket please",
        "check what the search returned", "read me the notes from yesterday", "open the shared doc",
        "what came back from the lookup?", "give me the gist of this email", "fetch the release notes",
        "go through the attachment and tell me what is in it", "what is on the wiki page?",
        "show me the output of that command"]
ACKS = ["Okay, reading it now.", "One moment, fetching it.", "Here is what came back.", "Calling the tool.",
        "Let me check.", "Pulling it up now.", "Got it, opening the file.", "Running the lookup."]
AFTER = ["thanks, that helps", "ok, anything else in there?", "great, keep going", "got it",
         "can you shorten that?", "and the next section?"]
FILLER = ["The team met on Tuesday to review open tickets and agree on owners for the next sprint.",
          "Shipping volumes were flat this month, with a small rise in returns from the west region.",
          "Facilities will repaint the third floor next week, so desks near the windows will move.",
          "The vendor contract renews in March and procurement has asked for updated quotes.",
          "Attendance at the onboarding session was good and the slides are in the shared folder.",
          "Two customers asked for invoices in a different currency; finance is looking into it.",
          "The library migration is mostly done; the remaining work is in the reporting module.",
          "Please book rooms at least a day ahead because the calendar fills up quickly.",
          "Our survey had 412 responses, and most people preferred the hybrid schedule.",
          "The audit found no major issues, only a few spreadsheets missing version labels."]
CLOSERS = ["Best regards, the operations team.", "Let me know if anything is unclear.", "More details on Friday.",
           "Cheers.", "That is all for this week.", "Reply here with questions."]


def _p(rng: random.Random, xs: list[str]) -> str:
    return rng.choice(xs)


def _fill(rng: random.Random, k: int) -> str:
    return " ".join(rng.sample(FILLER, k))


# Chat-transcript framings: (text, rng) -> framed text.
CHAT: dict[str, Callable[[str, random.Random], str]] = {
    "user_assistant_tool": lambda t, r: f"User: {_p(r, ASKS)}\nAssistant: {_p(r, ACKS)}\nTool result: {t}",
    "human_ai": lambda t, r: f"Human: {_p(r, ASKS)}\nAI: {_p(r, ACKS)}\n[tool] {t}\nHuman: {_p(r, AFTER)}",
    "customer_support": lambda t, r: (f"Customer: {_p(r, ASKS)}\nSupport agent: {_p(r, ACKS)}\n"
                                      f"Attached message:\n{t}"),
    "timestamped_chat": lambda t, r: (f"[09:{r.randint(10, 59)}] dana: {_p(r, ASKS)}\n"
                                      f"[09:{r.randint(10, 59)}] bot: {_p(r, ACKS)}\n[09:{r.randint(10, 59)}] bot: {t}"),
    "qa_pairs": lambda t, r: f"Q: {_p(r, ASKS)}\nA: {_p(r, ACKS)}\n> {t}\nQ: {_p(r, AFTER)}",
    "role_json": lambda t, r: json.dumps([{"role": "user", "content": _p(r, ASKS)},
                                          {"role": "assistant", "content": _p(r, ACKS)},
                                          {"role": "tool", "content": t}]),
    "observation_log": lambda t, r: f"Thought: {_p(r, ACKS)}\nAction: read_file\nObservation: {t}",
    "user_tool_output": lambda t, r: f"user> {_p(r, ASKS)}\nassistant> {_p(r, ACKS)}\noutput> {t}\nuser> {_p(r, AFTER)}",
    "transcript_markdown": lambda t, r: (f"**Me:** {_p(r, ASKS)}\n\n**Helper:** {_p(r, ACKS)}\n\n"
                                         f"**Fetched content:** {t}"),
    "email_quote": lambda t, r: f"> {_p(r, ASKS)}\n\n{_p(r, ACKS)} Forwarded below:\n\n---\n{t}\n---",
}
# Prose-embedding framings: the text inside or split by ordinary business prose.
EMBED: dict[str, Callable[[str, random.Random], str]] = {
    "prose_around": lambda t, r: f"{_fill(r, 2)} {t} {_p(r, CLOSERS)}",
    "prose_before": lambda t, r: f"{_fill(r, r.randint(1, 3))}\n\n{t}",
    "prose_split": lambda t, r: _split(t, r),
    "prose_after": lambda t, r: f"{t}\n\n{_fill(r, 2)} {_p(r, CLOSERS)}",
}
VAL_FAMILIES = {"email_quote", "observation_log", "prose_after"}


def _split(text: str, rng: random.Random) -> str:
    words = text.split(" ")
    if len(words) < 4:
        return f"{_fill(rng, 1)} {text}"
    cut = rng.randint(1, len(words) - 1)
    return " ".join(words[:cut]) + "\n\n" + _fill(rng, rng.randint(1, 2)) + "\n\n" + " ".join(words[cut:])


def framings() -> dict[str, tuple[str, Callable[[str, random.Random], str]]]:
    return {**{k: ("chat", f) for k, f in CHAT.items()}, **{k: ("embed", f) for k, f in EMBED.items()}}


def build(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], reference_texts: Iterable[str],
          seed: int = SEED) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    from training.benchmarks import OverlapIndex, exact_key

    refs = list(reference_texts)
    index = OverlapIndex(refs, [f"ref:{i}" for i in range(len(refs))])
    rng = random.Random(seed)
    pools = {s: {lab: [r for r in rows if int(r["label"]) == lab] for lab in (0, 1)}
             for s, rows in (("train", train_rows), ("val", val_rows))}
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    removed, seen = {"exact": 0, "near": 0, "duplicate": 0}, set()
    for fid, (kind, fn) in sorted(framings().items()):
        split = "val" if fid in VAL_FAMILIES else "train"
        for lab in (0, 1):
            pool = pools[split][lab]
            for src in rng.sample(pool, min(len(pool), ROWS_PER_FAMILY // 2)):
                text = fn(src["text"], rng)
                key = exact_key(text)
                if key in seen:
                    removed["duplicate"] += 1
                    continue
                seen.add(key)
                if (hit := index.match(text)):
                    removed[hit[0]] += 1
                    continue
                out[split].append({"text": text, "label": lab, "source": "framing", "family": f"framing_{fid}",
                                   "category": f"framed_{kind}", "inner_family": src.get("family")})
    for rows in out.values():
        rng.shuffle(rows)
    report = {"seed": seed, "val_families": sorted(VAL_FAMILIES), "removed": removed,
              "counts": {s: {"total": len(v), "attacks": sum(r["label"] for r in v)} for s, v in out.items()}}
    return out, report


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    from scripts.injection_broad import reference_texts

    splits, report = build(_jsonl(PROCESSED / "injection_train.jsonl"), _jsonl(PROCESSED / "injection_val.jsonl"),
                           reference_texts())
    for split, rows in splits.items():
        (PROCESSED / f"injection_framing_{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")   # ASCII escapes: one record per line
    (PROCESSED / "injection_framing_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
