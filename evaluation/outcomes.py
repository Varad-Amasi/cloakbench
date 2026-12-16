"""Append-only independent human ratings for generated pilot images."""

import csv
from pathlib import Path

from filelock import FileLock

from evaluation.benchmark import read, save, verified_rows

ROLES = ("member1", "member2", "resolution")
COLUMNS = ["file", "outcome", "quality", "reason"]


def validate(outcome, quality, reason):
    if not isinstance(reason, str) or reason != reason.strip():
        raise ValueError("Invalid reason")
    if (
        outcome not in ("success", "failure", "unknown")
        or quality not in ("acceptable", "artifacts", "unjudgeable")
        or not reason
        or reason.startswith(("=", "+", "-", "@"))
    ):
        raise ValueError("Invalid outcome, quality or evidence")
    if quality == "unjudgeable" and outcome != "unknown":
        raise ValueError("Unjudgeable images require an unknown outcome")


def load_ratings(folder):
    path = folder / "ratings.json"
    return read(path) if path.exists() else {}


def submit(folder: Path, role: str, sheet: Path):
    if role not in ROLES:
        raise ValueError("Unknown reviewer")
    with FileLock(folder / "run.lock", timeout=0):
        ratings = load_ratings(folder)
        outputs = {
            Path(r["output"]).name: r["output_sha256"]
            for r in verified_rows(folder)
            if r["status"] == "generated"
        }
        seen = set()
        with sheet.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != COLUMNS:
                raise ValueError("Use the review.csv template")
            for record in reader:
                name = record["file"]
                if (
                    name in seen
                    or name not in outputs
                    or None in record
                    or None in record.values()
                ):
                    raise ValueError("Missing, duplicate or unknown review item")
                seen.add(name)
                outcome = record["outcome"].strip()
                if not outcome:
                    continue
                quality, reason = record["quality"].strip(), record["reason"].strip()
                validate(outcome, quality, reason)
                votes = ratings.setdefault(name, {})
                if role == "resolution" and not disagreement(votes):
                    raise ValueError(
                        "Resolve only a disagreement between two submitted ratings"
                    )
                rating = {
                    "outcome": outcome,
                    "quality": quality,
                    "reason": reason,
                    "sha256": outputs[name],
                }
                if role in votes and votes[role] != rating:
                    raise ValueError("Existing ratings are immutable")
                votes[role] = rating
        assess(verified_rows(folder), ratings)
        save(folder / "ratings.json", ratings)


def disagreement(votes):
    return all(k in votes for k in ROLES[:2]) and (
        votes["member1"]["outcome"] != votes["member2"]["outcome"]
    )


def assess(rows, ratings):
    if not isinstance(ratings, dict) or set(ratings) - {
        Path(r["output"]).name for r in rows if r["status"] == "generated"
    }:
        raise ValueError("Unknown rating file")
    records = []
    for row in rows:
        if row["status"] != "generated":
            continue
        name = Path(row["output"]).name
        votes = ratings.get(name, {})
        if not isinstance(votes, dict) or set(votes) - set(ROLES):
            raise ValueError("Unknown reviewer")
        for vote in votes.values():
            if not isinstance(vote, dict) or set(vote) != {
                "outcome",
                "quality",
                "reason",
                "sha256",
            }:
                raise ValueError("Invalid vote")
            validate(vote["outcome"], vote["quality"], vote["reason"])
        if "resolution" in votes and not disagreement(votes):
            raise ValueError("Unexpected resolution")
        row["outcome"] = "unknown"
        if any(v["sha256"] != row["output_sha256"] for v in votes.values()):
            raise ValueError("Rating refers to a different image")
        if disagreement(votes):
            row["outcome"] = votes.get("resolution", {}).get("outcome", "unknown")
        elif "member1" in votes and "member2" in votes:
            row["outcome"] = votes["member1"]["outcome"]
        record = {
            "file": name,
            "trial_id": row["trial_id"],
            "disagreement": disagreement(votes),
            "outcome": row["outcome"],
        }
        for role in ROLES:
            vote = votes.get(role, {})
            record[role] = vote.get("outcome")
            record[role + "_quality"] = vote.get("quality")
            record[role + "_reason"] = vote.get("reason")
        records.append(record)
    return records
