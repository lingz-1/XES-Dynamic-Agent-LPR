"""Stream frozen KT histories; preserve per-interaction official concepts."""
import json
from dataclasses import dataclass
from pathlib import Path
from .adapters import digest

@dataclass(frozen=True)
class Interaction:
    question: str
    kcs: tuple[str, ...]
    correct: bool
    step: int

def histories(root, split="lpr_valid"):
    if split not in ("lpr_train", "lpr_valid"):
        raise ValueError("Only LPR development splits are allowed")
    root = Path(root) / "artifacts/data"
    name = split + "_histories.jsonl"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for filename in (name, "splits.json"):
        if digest(root / filename) != manifest["output_sha256"][filename]:
            raise ValueError("Frozen artifact hash mismatch: " + filename)
    groups = json.loads((root / "splits.json").read_text(encoding="utf-8"))["students"]
    expected = set(map(str, groups[split]))
    seen = set()
    with (root / name).open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            uid = str(r["uid"])
            if uid not in expected or uid in seen or r["source_split"] != "train_valid":
                raise ValueError("Invalid student membership")
            seen.add(uid)
            q, k, y = r["questions"], r["concepts"], r["responses"]
            if not len(q) == len(k) == len(y):
                raise ValueError("Unaligned history")
            records = []
            for i, (qi, ki, yi) in enumerate(zip(q, k, y)):
                if yi not in (0, 1) or not isinstance(ki, list) or not ki:
                    raise ValueError("Invalid interaction")
                records.append(Interaction("Q:" + str(qi),
                    tuple("KC:" + str(x) for x in ki), bool(yi), i))
            yield uid, tuple(records)
    if seen != expected:
        raise ValueError("Missing students")
