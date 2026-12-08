"""A local ledger of Apify spend, so a project-wide budget is never exceeded.

Before a run the worst case (its spend cap) is written to the ledger; after the
run the entry is replaced by what the run reports it charged. A crash in
between therefore leaves the worst case on the books, never an untracked run.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

MIN_RUN_USD = 0.01  # below this there is no point starting an actor
FINAL_AFTER_MINUTES = 60  # after this a run's reported cost is taken as final


class BudgetExceeded(RuntimeError):
    pass


class SpendLedger:
    def __init__(self, path: Path, budget_usd: float) -> None:
        self.path = path
        self.budget_usd = budget_usd

    def _runs(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))["runs"]

    def _save(self, runs: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"budget_usd": self.budget_usd, "spent_usd": _total(runs), "runs": runs}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @property
    def spent_usd(self) -> float:
        return _total(self._runs())

    @property
    def remaining_usd(self) -> float:
        return round(self.budget_usd - self.spent_usd, 6)

    def reserve(self, actor_id: str, wanted_usd: float | None) -> float:
        """Book the worst case for a run and return its spend cap. Raises if nothing is left."""
        remaining = self.remaining_usd
        if remaining < MIN_RUN_USD:
            raise BudgetExceeded(
                f"Apify budget used up: ${self.spent_usd:.2f} of ${self.budget_usd:.2f} "
                f"(ledger: {self.path})"
            )
        cap = round(remaining if wanted_usd is None else min(wanted_usd, remaining), 6)
        runs = self._runs()
        runs.append(
            {
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "actor": actor_id,
                "usd": cap,
                "basis": "reserved: worst case, run not settled",
            }
        )
        self._save(runs)
        return cap

    def settle(self, usd: float, basis: str, run_id: str | None = None) -> None:
        """Replace the latest reservation with the amount actually charged."""
        runs = self._runs()
        runs[-1].update(usd=round(usd, 6), basis=basis)
        if run_id:
            runs[-1]["run_id"] = run_id
        self._save(runs)

    def open_runs(self) -> list[tuple[int, str]]:
        """(index, run id) of runs young enough that Apify may still be booking charges."""
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=FINAL_AFTER_MINUTES)
        return [
            (index, run["run_id"])
            for index, run in enumerate(self._runs())
            if run.get("run_id") and datetime.fromisoformat(run["at"]) > cutoff
        ]

    def update(self, index: int, usd: float) -> None:
        runs = self._runs()
        runs[index]["usd"] = round(usd, 6)
        self._save(runs)


def _total(runs: list[dict[str, Any]]) -> float:
    return round(sum(float(r["usd"]) for r in runs), 6)
