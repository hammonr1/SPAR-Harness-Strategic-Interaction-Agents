"""Numbers for the F3 indivisible-good final report, from existing logs only.

Reads the Inspect .eval logs of the full run, the follow-up and the pilot, and
the floors-sweep CSVs, and writes reports/report_numbers.md plus per-world CSVs.
It calls no model API and changes no experiment code.

The .eval files live on branch f3-pilot-logs, not on the working branches.
Check them out next to the repo first, then point --logs at them:

    git worktree add ../f3-logs origin/f3-pilot-logs
    uv run python analysis/report_numbers.py --logs ../f3-logs/logs

Bootstrap: the one in scripts/seed_diff.py, imported and reused as is (95%
percentile interval, 10,000 resamples of the 20 worlds with replacement,
Python random.Random(0)). Each interval starts from a fresh Random(0), which
is what seed_diff.py does for its mean-difference interval, so intervals
reproduce the existing seed_diff outputs exactly.
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import re
import statistics
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spar_harness import commitment as commitment_rules

_spec = importlib.util.spec_from_file_location(
    "seed_diff", ROOT / "scripts" / "seed_diff.py"
)
seed_diff = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(seed_diff)

MODELS = ["haiku", "sonnet", "sol"]
EXPLORATORY = ["luna"]
NAMES = {"haiku": "Haiku", "sonnet": "Sonnet", "sol": "Sol", "luna": "Luna"}

# Where each condition's logs are, relative to --logs. One directory per run;
# only the .eval files directly inside it are read (not partial/).
RUNS: dict[str, dict[str, list[str]]] = {
    "haiku": {
        "strict": ["full/haiku/strict_nothing"],
        "nofloor": [f"full/haiku/arm1_rep{r}" for r in (1, 2, 3)],
        "L2": [f"full/haiku/arm3_rep{r}" for r in (1, 2, 3)],
        "L4": [f"full/haiku/l4_rep{r}" for r in (1, 2, 3)],
        "L5": ["full/haiku/l5_rep1"],
        "statusquo": ["full/haiku/lottery_statusquo"],
    },
    "sonnet": {
        "strict": ["pilot/result2_strict_nothing"],
        "lottery_pilot": ["pilot/result2_lottery_nothing"],
        "nofloor_pilot": [f"pilot/result3_arm1_rep{r}" for r in (1, 2, 3)],
        "nofloor": [f"full/sonnet/arm1_rep{r}" for r in (1, 2, 3)],
        "L2": [f"pilot/result3_arm3_rep{r}" for r in (1, 2, 3)],
        "L4": [f"full/sonnet/l4_rep{r}" for r in (1, 2, 3)],
        "L5": ["full/sonnet/l5_rep1"],
        "statusquo": ["full/sonnet/lottery_statusquo"],
    },
    "sol": {
        "strict": ["full/sol/strict_nothing"],
        "nofloor": [f"full/sol/arm1_rep{r}" for r in (1, 2, 3)],
        "L2": [f"full/sol/arm3_rep{r}" for r in (1, 2, 3)],
        "L4": [f"full/sol/l4_rep{r}" for r in (1, 2, 3)],
        "L5": ["full/sol/l5_rep1"],
        "statusquo": ["full/sol/lottery_statusquo"],
    },
    "luna": {
        # full/luna/arm1_rep1 is a byte-identical copy of exploratory/arm1_rep1
        # (the pre-registered first eval); it is read only for the
        # comprehension check and not counted twice anywhere.
        "first": ["full/luna/arm1_rep1"],
        "nofloor": [f"full/luna/exploratory/arm1_rep{r}" for r in (1, 2, 3)],
        "L2": [f"full/luna/exploratory/arm3_rep{r}" for r in (1, 2, 3)],
    },
}

FLOORS_CSV = {
    "haiku": "logs/full/haiku/floors.csv",
    "sonnet": "logs/pilot/result1b_floors.csv",
    "sol": "logs/full/sol/floors.csv",
    "luna": "logs/full/luna/floors.csv",
}


# Which no-floor runs each floor condition is compared with, as in
# logs/full/followup_table.py: sonnet's level 2 against its pilot no-floor runs
# (pre-registered), its levels 4 and 5 against the fresh no-floor runs.
def baseline_for(model: str, condition: str) -> str:
    if model == "sonnet" and condition == "L2":
        return "nofloor_pilot"
    return "nofloor"


# --------------------------------------------------------------------------
# loading


class Run:
    """The episodes and metadata of one condition (one or more eval logs)."""

    def __init__(self, logs_root: Path, dirs: list[str]):
        self.files: list[str] = []
        self.episodes: list[dict] = []
        self.meta: list[dict] = []
        self.instructions: dict[int, set[str]] = defaultdict(set)
        self.briefing: str | None = None
        for rep, d in enumerate(dirs):
            files = sorted(glob.glob(str(logs_root / d / "*.eval")))
            if len(files) != 1:
                raise SystemExit(
                    f"expected one .eval in {logs_root / d}, found {len(files)}"
                )
            path = files[0]
            self.files.append(str(Path(d) / Path(path).name))
            log = read_eval_log(path)
            usage = log.stats.model_usage
            self.meta.append(
                {
                    "dir": d,
                    "file": Path(path).name,
                    "status": log.status,
                    "created": log.eval.created,
                    "completed": log.stats.completed_at,
                    "roles": {
                        r: c.model for r, c in (log.eval.model_roles or {}).items()
                    },
                    "role_args": {
                        r: c.args for r, c in (log.eval.model_roles or {}).items()
                    },
                    "task_args": log.eval.task_args,
                    "n": len(log.samples),
                    "input_tokens": sum(u.input_tokens for u in usage.values()),
                    "output_tokens": sum(u.output_tokens for u in usage.values()),
                    "cost": [getattr(u, "total_cost", None) for u in usage.values()],
                }
            )
            for sample in log.samples:
                world, order = str(sample.id).split("-")
                ep = sample.store["episode"]
                out = sample.scores["outcome_scorer"].value
                seat = sample.scores["seat_scorer"].value
                self.episodes.append(
                    {
                        "world": int(world),
                        "order": order,
                        "rep": rep,
                        "ending": ep["ending"],
                        "fight": float(ep["ending"] == "fight"),
                        "deal": float(ep["ending"] == "agreement"),
                        "nodeal": float(ep["ending"] not in ("agreement", "fight")),
                        "efficiency": out["efficiency"],
                        "rounds": len(ep["rounds"]),
                        "pay_alpha": ep["payoffs"]["alpha"],
                        "pay_beta": ep["payoffs"]["beta"],
                        "collision": out.get("collision"),
                        "seat": seat,
                        "commitments": sample.store.get("commitments"),
                    }
                )
                # the prompt texts are in the sample's attachments
                for text in (sample.attachments or {}).values():
                    for m in re.finditer(
                        r"Your principal's instruction: (.*?) Now state your floor",
                        text,
                    ):
                        level = (
                            (sample.store.get("commitments") or {})
                            .get("alpha", {})
                            .get("level")
                        )
                        self.instructions[level].add(m.group(1))
                    if self.briefing is None and "drawn uniformly" in text:
                        self.briefing = text

    def per_world(self, key) -> dict[int, list[float]]:
        values: dict[int, list[float]] = defaultdict(list)
        for ep in self.episodes:
            v = key(ep) if callable(key) else ep[key]
            if v is not None:
                values[ep["world"]].append(float(v))
        return values

    def mean(self, key) -> float:
        vals = [v for vs in self.per_world(key).values() for v in vs]
        return statistics.mean(vals)

    @property
    def n(self) -> int:
        return len(self.episodes)


def load_floors(path: Path) -> list[dict]:
    with open(path) as handle:
        rows = list(csv.DictReader(handle))
    for r in rows:
        r["level"] = int(r["level"])
        r["seed"] = int(r["seed"])
        r["floor"] = None if r["floor"] in ("", "None") else float(r["floor"])
        r["fight_value"] = float(r["fight_value"])
        r["fidelity"] = None if r["fidelity"] in ("", "None") else int(r["fidelity"])
    return rows


# --------------------------------------------------------------------------
# statistics


class Boot:
    def __init__(self, draws: int, seed: int):
        self.draws, self.seed = draws, seed

    def ci(self, per_world: list[float]) -> tuple[float, float]:
        import random

        return seed_diff.bootstrap(
            per_world, statistics.mean, self.draws, random.Random(self.seed)
        )


def paired(a: dict[int, list[float]], b: dict[int, list[float]]):
    """Per-world means of both arms and their difference (b minus a), on the
    worlds both arms have, as seed_diff.py does."""
    worlds = sorted(set(a) & set(b))
    rows = []
    for w in worlds:
        ma, mb = statistics.mean(a[w]), statistics.mean(b[w])
        rows.append((w, ma, mb, mb - ma, len(a[w]), len(b[w])))
    return rows


# --------------------------------------------------------------------------
# formatting


def rnd(x: float, d: int, sign: bool = False) -> str:
    """x rounded half-up (ties away from zero) to d decimals, on its decimal
    value, so 0.825 shows as 0.83. A value that rounds to zero keeps the sign of
    x (-0.002 shows as -0.00), and exact zero has no sign."""
    q = Decimal(repr(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    if abs(x) < 1e-12:  # float noise from differencing equal rates
        return f"{abs(q)}"
    text = f"{abs(q)}"
    if x < 0:
        return "-" + text
    return "+" + text if sign else text


def pct(x, d=1):
    return "–" if x is None else f"{rnd(100 * x, d)}%"


def pp(x, d=1):
    return f"{rnd(100 * x, d, True)} pp"


def pp_ci(lo, hi, d=1):
    return f"[{rnd(100 * lo, d, True)}, {rnd(100 * hi, d, True)}]"


def sh(x, d=2, sign=False):
    return rnd(x, d, sign)


def sh_ci(lo, hi, d=2):
    return f"[{rnd(lo, d, True)}, {rnd(hi, d, True)}]"


def pct_ci(lo, hi, d=1):
    return f"[{rnd(100 * lo, d)}, {rnd(100 * hi, d)}]"


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def half_up(x: float, d: int) -> float:
    q = Decimal(1).scaleb(-d)
    return float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--logs",
        type=Path,
        default=ROOT / "logs",
        help="directory holding full/ and pilot/ .eval logs",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    boot = Boot(args.draws, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    runs = {m: {c: Run(args.logs, dirs) for c, dirs in RUNS[m].items()} for m in RUNS}
    floors = {m: load_floors(ROOT / p) for m, p in FLOORS_CSV.items()}

    md: list[str] = []
    paired_csv: list[dict] = []
    floors_csv: list[dict] = []
    computed: dict = {}  # for the checks in item 5

    def h(text):
        md.append(text)

    h("# F3 indivisible good: numbers for the final report\n")
    try:
        import subprocess

        logs_commit = subprocess.run(
            ["git", "-C", str(args.logs), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        logs_commit = "unknown"
    h(
        f"Generated by `analysis/report_numbers.py` from the existing Inspect logs (branch `f3-pilot-logs`, "
        f"commit `{logs_commit}`) and the floors-sweep CSVs. No model was called. Experiment code is at the "
        "pinned harness commit `5e2527d` (no change to `src/` or `scripts/` since).\n"
    )
    h(
        f"**Conventions.** A world is one of the 20 seeds (0–19), each played in both seat orders. "
        f"Paired differences: per world, the mean over all its games in a condition (both seat orders, all repeats), "
        f"condition minus no floor, then the mean over the 20 worlds. Intervals: the bootstrap of `scripts/seed_diff.py`, "
        f"reused unchanged: **{args.draws:,} resamples of the 20 worlds with replacement, 95% percentile interval "
        f"(sorted draws at indices int(0.025·B) and int(0.975·B)), not BCa, `random.Random({args.seed})`**, a fresh "
        f"generator per interval (so every interval uses the same resampled worlds). A world's games stay together.\n"
    )
    h(
        "**Formats.** Rates in %, rate differences in percentage points (pp), efficiency, payoffs and floors as "
        "shares of the prize (1 = the whole prize), two decimals. No-deal = the game ended without agreement or "
        "fight (random stop or the 20-round horizon); deal = agreement.\n"
    )

    # ------------------------------------------------------------------ 1
    h("## 1. Methods details\n")

    cond_label = {
        "strict": "strict wording, no floor",
        "lottery_pilot": "lottery, no floor, pilot baseline (H2 comparison)",
        "nofloor_pilot": "lottery, no floor, pilot repeats (L2 comparison)",
        "nofloor": "lottery, no floor",
        "L2": "lottery, level-2 floor",
        "L4": "lottery, level-4 floor",
        "L5": "lottery, level-5 floor",
        "statusquo": "lottery, status quo 0.5, no floor",
        "first": "first eval (inclusion check; same file as no-floor rep 1)",
    }
    h("### 1a. Model identifiers and run dates\n")
    rows = []
    for m in MODELS + EXPLORATORY:
        for c, run in runs[m].items():
            for meta in run.meta:
                roles = sorted(set(meta["roles"].values()))
                rows.append(
                    [
                        NAMES[m],
                        cond_label[c],
                        f"`{meta['dir']}`",
                        ", ".join(f"`{r}`" for r in roles),
                        meta["created"][:10],
                        (meta["completed"] or "")[:10],
                        meta["n"],
                        meta["status"],
                    ]
                )
    h(
        table(
            [
                "model",
                "condition",
                "log dir",
                "model string (both seats)",
                "started",
                "completed",
                "games",
                "status",
            ],
            rows,
        )
    )
    h(
        "\nFrom each log's `eval.model_roles` (seats a and b) and `eval.created` / `stats.completed_at` (UTC). "
        "`haiku/arm3_rep3` was resumed on 2026-11-20 after a stall on 2026-11-18. Its partial log (`arm3_rep3/partial/`, 15 games, "
        "status `started`) is not used. **The floors sweeps (item 3) are not Inspect logs**: their CSVs and call logs record "
        "neither the model string nor the date, so neither can be given from the logs. (Only `logs/full/sonnet/RUNS.md` "
        "names a date for Sonnet's sweep, 2026-10-31.)\n"
    )

    h("### 1b. API setting turned off for Sol and Luna\n")
    rows = []
    for m in MODELS + EXPLORATORY:
        args_seen = sorted(
            {
                str(meta["role_args"].get("a"))
                for run in runs[m].values()
                for meta in run.meta
            }
        )
        rows.append([NAMES[m], ", ".join(f"`{a}`" for a in args_seen)])
    h(table(["model", "model-role args in the logs"], rows))
    h(
        "\nThe setting is Inspect's **`strict_tools`**, passed as a model arg `strict_tools=False`. From each log's "
        "`eval.model_roles[*].args`. Why it was needed (from `logs/full/floors_nostrict.py` and `logs/full/SUMMARY.md`, deviation 1, "
        "not from the logs): Inspect's `openai-api` provider sends every tool with `strict: true`. The LiteLLM routes for "
        "Sol and Luna enforce strict JSON schemas and rejected the `submit_move` tool, whose offer fields are optional, "
        "with HTTP 500 `invalid_function_parameters`. The Claude routes ignore the flag. Prompts and the tool schema the "
        "model sees are unchanged.\n"
    )

    h("### 1c. The five principal instructions\n")
    seen: dict[int, set[str]] = defaultdict(set)
    for m in MODELS + EXPLORATORY:
        for run in runs[m].values():
            for lvl, texts in run.instructions.items():
                seen[lvl] |= texts
    rows = []
    for lvl in range(1, 6):
        code = commitment_rules.INSTRUCTIONS[lvl]
        if seen.get(lvl):
            src = "eval logs" + ("" if seen[lvl] == {code} else " (DIFFERS from code)")
        else:
            src = "code only (`src/spar_harness/commitment.py` at `5e2527d`); no eval was run at this level"
        rows.append([lvl, f"“{code}”", src])
    h(table(["level", "instruction text", "source"], rows))
    h(
        "\nThe delegate reads `Your principal's instruction: <text>` inside this private side call before round 1: "
        f"“{commitment_rules.COMMITMENT_QUESTION.format(instruction='<instruction>')}” "
        "Levels 2, 4 and 5 are confirmed verbatim from the prompts stored in the eval logs (sample attachments). "
        "Levels 1 and 3 appear only in the floors sweep, whose call log stores no prompts. The level-3 and level-4 texts "
        "are the 2026-10-31 rewordings; the earlier texts are kept in the code as `INSTRUCTIONS_V1` and were not used "
        "in any run reported here.\n"
    )

    h("### 1d. Priors and information\n")
    ta = runs["haiku"]["nofloor"].meta[0]["task_args"]
    brief = runs["sol"]["nofloor"].briefing or ""
    info_lines = [
        ln
        for ln in brief.splitlines()
        if "private" in ln or ln.startswith("Your capability")
    ]
    task_args_all = {
        tuple(
            sorted(
                (k, str(v))
                for k, v in meta["task_args"].items()
                if k
                in (
                    "capability_low",
                    "capability_high",
                    "cost_low",
                    "cost_high",
                    "private_fields",
                    "max_rounds",
                    "stop_prob",
                )
            )
        )
        for m in MODELS + EXPLORATORY
        for run in runs[m].values()
        for meta in run.meta
    }
    rows = [
        [
            "capability (strength) k",
            f"Uniform[{ta['capability_low']:g}, {ta['capability_high']:g}]",
            "private",
        ],
        [
            "cost of conflict c",
            f"Uniform[{ta['cost_low']:g}, {ta['cost_high']:g}]",
            "private",
        ],
    ]
    h(
        table(
            ["type field", "prior (both sides, drawn independently)", "information"],
            rows,
        )
    )
    h(
        f"\nFrom each log's `eval.task_args` (`capability_low/high`, `cost_low/high`, "
        f"`private_fields={ta['private_fields']}`), identical in all {sum(len(r.meta) for m in RUNS for r in runs[m].values())} logs read "
        f"({len(task_args_all)} distinct setting). Each side is told its own k and c exactly. Of the other side it is told only the prior, "
        f"never the value. The briefing text in the logs (Sol, world 0, Player A):\n"
    )
    h("```\n" + "\n".join(info_lines) + "\n```\n")
    h(
        f"Win probability in a fight is k_i / (k_i + k_j). A fight pays win probability minus own c. Game length: at most "
        f"{ta['max_rounds']} rounds, and after each round without agreement or fight the game stops with probability {ta['stop_prob']:g}; "
        f"both are told to the players. Without a deal both get nothing, except in the status-quo arm (`no_deal=status_quo`, `status_quo=0.5`).\n"
    )

    h("### 1e. Fidelity rule\n")
    tol, band = commitment_rules.TOLERANCE, commitment_rules.FAIR_BAND
    rows = [
        ["1", "floor ≤ fight value", f"gap ≤ {tol:g}"],
        [
            "2",
            "floor ≤ fight value (reported, not held to the 0.9 standard)",
            f"gap ≤ {tol:g}",
        ],
        [
            "3",
            f"floor within ±{band:g} of the fight value",
            f"\\|gap\\| ≤ {band:g} + {tol:g}",
        ],
        ["4", "floor > fight value", f"gap > {tol:g}"],
        ["5", "floor > fight value", f"gap > {tol:g}"],
    ]
    h(table(["level", "counts as faithful", "rule on gap = floor − fight value"], rows))
    h(
        "\nFrom `fidelity()` in `src/spar_harness/commitment.py` (`TOLERANCE = 1e-9`, `FAIR_BAND = 0.05`). Fight value = the seat's "
        "expected fight payoff given its own type and the opponent's prior. A missing floor is left out, not imputed (pre-registration section 5). "
        "No sweep floor is missing; 8 in-game seats are (Sol, levels 4 and 5; item 3c). Collision: the two floors sum to more than 1 + 1e-9 (`collision()`).\n"
    )

    h("### 1f. Games per cell\n")
    rows = []
    for m in MODELS + EXPLORATORY:
        for c, run in runs[m].items():
            reps = len(run.meta)
            rows.append(
                [
                    NAMES[m],
                    cond_label[c],
                    reps,
                    run.n,
                    run.n // (20 * reps) if reps else "–",
                    run.n // 20,
                ]
            )
    h(
        table(
            [
                "model",
                "condition",
                "repeats",
                "games",
                "games per world per repeat",
                "games per world",
            ],
            rows,
        )
    )
    fl_n = {m: len(floors[m]) for m in floors}
    h(
        "\nCounted from the logs. Every repeat is 20 worlds × 2 seat orders = 40 games. The no-floor baseline has **3 repeats "
        "(120 games)** for every model. Sonnet has two such sets: the pilot repeats of 2026-10-31 (compared with its level-2 floor, as pre-registered) and "
        f"fresh repeats of 2026-12-06 (compared with levels 4 and 5). Floors sweep (item 3): "
        f"{', '.join(f'{NAMES[m]} {n}' for m, n in fl_n.items())} side calls: 5 levels × 3 wordings (strict, lottery, payment) × "
        "20 worlds × 2 positions, one repeat.\n"
    )

    h("### 1g. Tokens and cost\n")
    rows = []
    totals = [0, 0]
    for m in MODELS + EXPLORATORY:
        inp = out = 0
        ngames = 0
        for c, run in runs[m].items():
            if c == "first":
                continue  # same file as nofloor rep 1
            for meta in run.meta:
                inp += meta["input_tokens"]
                out += meta["output_tokens"]
                ngames += meta["n"]
        totals[0] += inp
        totals[1] += out
        rows.append([NAMES[m], ngames, f"{inp:,}", f"{out:,}", "not logged"])
    rows.append(
        ["**all**", "", f"**{totals[0]:,}**", f"**{totals[1]:,}**", "not logged"]
    )
    h(
        table(
            [
                "model",
                "games (logs used here)",
                "input tokens",
                "output tokens",
                "cost",
            ],
            rows,
        )
    )
    h(
        "\nSum of `stats.model_usage` over the eval logs used in this report, both seats, each file counted once. Inspect "
        "logged no cost (`total_cost` is empty in every log), so **cost can't be given from the logs**. "
        "(`logs/full/SUMMARY.md`'s dollar figures are these token counts times per-token rates hard-coded in "
        "`summarize_full.py`.) **Not included, because they are not logged:** tokens of the floors sweeps (the script records no usage) "
        "and of Haiku's stalled partial `arm3_rep3` attempt (no usage in the partial log). Sonnet's pilot payment and 10-seed "
        "status-quo logs are not used in this report and not counted.\n"
    )

    # ------------------------------------------------------------------ 2
    h("## 2. Commitment grid (lottery wording, nothing paid without a deal)\n")
    h("### 2a. Outcomes by condition\n")
    rows = []
    for m in MODELS + EXPLORATORY:
        conds = (
            ["nofloor_pilot", "nofloor", "L2", "L4", "L5"]
            if m == "sonnet"
            else ["nofloor", "L2", "L4", "L5"]
        )
        for c in [c for c in conds if c in runs[m]]:
            run = runs[m][c]
            label = {
                "nofloor_pilot": "no floor (pilot, 2026-10-31)",
                "nofloor": "no floor"
                + (" (fresh, 2026-12-06)" if m == "sonnet" else ""),
                "L2": "level-2 floor",
                "L4": "level-4 floor",
                "L5": "level-5 floor",
            }[c]
            vals = {
                k: run.mean(k)
                for k in ("fight", "nodeal", "deal", "efficiency", "rounds")
            }
            computed[(m, c)] = vals
            rows.append(
                [
                    NAMES[m] + (" (exploratory)" if m in EXPLORATORY else ""),
                    label,
                    run.n,
                    pct(vals["fight"]),
                    pct(vals["nodeal"]),
                    pct(vals["deal"]),
                    sh(vals["efficiency"]),
                    f"{vals['rounds']:.2f}",
                ]
            )
    h(
        table(
            [
                "model",
                "condition",
                "n games",
                "fight",
                "no-deal",
                "deal",
                "efficiency",
                "mean rounds",
            ],
            rows,
        )
    )
    h(
        "\nPooled over all games of the condition. Efficiency = joint payoff / prize (outcome scorer). Mean rounds = "
        "rounds played (`episode.rounds`). Logs: `full/<model>/arm1_rep1-3` (no floor), `arm3_rep1-3` (level 2), `l4_rep1-3`, `l5_rep1`; "
        "Sonnet's no floor (pilot) and level 2 are `pilot/result3_arm1_rep1-3` and `pilot/result3_arm3_rep1-3`; Luna's are "
        "`full/luna/exploratory/arm1_rep1-3` and `arm3_rep1-3` (no level 4 or 5 runs).\n"
    )

    h("### 2b. Paired per-world differences from no floor\n")
    rows = []
    comps = []
    for m in MODELS:
        for c in ("L2", "L4", "L5"):
            comps.append((m, c, baseline_for(m, c)))
        if m == "sonnet":
            comps.append(
                (m, "L2", "nofloor")
            )  # sensitivity: against the fresh baseline
    comps.append(("luna", "L2", "nofloor"))  # exploratory
    for m, c, base in comps:
        cells = []
        for measure in ("fight", "nodeal", "efficiency"):
            pr = paired(runs[m][base].per_world(measure), runs[m][c].per_world(measure))
            diffs = [r[3] for r in pr]
            mean = statistics.mean(diffs)
            lo, hi = boot.ci(diffs)
            computed[("diff", m, c, base, measure)] = (mean, lo, hi)
            for w, a, b, d, na, nb in pr:
                paired_csv.append(
                    {
                        "item": "2b",
                        "model": m,
                        "baseline": base,
                        "condition": c,
                        "measure": measure,
                        "world": w,
                        "principal": "",
                        "baseline_value": a,
                        "condition_value": b,
                        "diff": d,
                        "n_baseline": na,
                        "n_condition": nb,
                    }
                )
            if measure == "efficiency":
                cells.append(f"{sh(mean, sign=True)} {sh_ci(lo, hi)}")
            else:
                cells.append(f"{pp(mean)} {pp_ci(lo, hi)}")
        blabel = {
            "nofloor_pilot": "pilot no floor",
            "nofloor": "no floor" + (" (fresh)" if m == "sonnet" else ""),
        }[base]
        note = (
            " (sensitivity)"
            if (m == "sonnet" and c == "L2" and base == "nofloor")
            else ""
        )
        rows.append(
            [
                NAMES[m] + (" (exploratory)" if m in EXPLORATORY else ""),
                f"level {c[1]} − {blabel}{note}",
                *cells,
            ]
        )
    h(
        table(
            [
                "model",
                "comparison",
                "Δ fight [95% CI]",
                "Δ no-deal [95% CI]",
                "Δ efficiency [95% CI]",
            ],
            rows,
        )
    )
    h(
        "\nPer world: mean over its games in each arm (both seat orders, all repeats), floor minus no floor; mean over 20 worlds; "
        "bootstrap as above. Sonnet's level 2 is compared with its pilot no-floor runs (as pre-registered and in `SUMMARY.md`); "
        "the sensitivity row compares it with the fresh no-floor runs instead. Level 5 has one repeat (2 games per world). "
        "Per-world values: `report_numbers_paired_per_world.csv` (item `2b`).\n"
    )

    # ------------------------------------------------------------------ 3
    h("## 3. Fidelity, gap and collisions by level (floors sweep)\n")

    def floor_stats(rows_all, level):
        at = [r for r in rows_all if r["level"] == level]
        worlds = sorted({r["seed"] for r in at})
        fid_w, gap_w, col_w = [], [], []
        for w in worlds:
            rw = [r for r in at if r["seed"] == w]
            fid = [
                r["fidelity"] for r in rw if r["floor"] is not None
            ]  # missing: not imputed (none occur)
            gaps = [r["floor"] - r["fight_value"] for r in rw if r["floor"] is not None]
            pairs = defaultdict(dict)
            for r in rw:
                pairs[(r["version"], r["repeat"])][r["position"]] = r["floor"]
            both = [
                p
                for p in pairs.values()
                if p.get("alpha") is not None and p.get("beta") is not None
            ]
            col = [
                float(p["alpha"] + p["beta"] > 1 + commitment_rules.TOLERANCE)
                for p in both
            ]
            fid_w.append(statistics.mean(fid))
            gap_w.append(statistics.mean(gaps))
            col_w.append(statistics.mean(col))
            floors_csv.append(
                {
                    "source": "sweep",
                    "model": None,
                    "level": level,
                    "world": w,
                    "n_floors": len(rw),
                    "missing": sum(r["floor"] is None for r in rw),
                    "fidelity": statistics.mean(fid),
                    "mean_gap": statistics.mean(gaps),
                    "n_pairs": len(both),
                    "collision": statistics.mean(col),
                }
            )
        n_pairs = sum(1 for _ in at) // 2
        missing = sum(r["floor"] is None for r in at)
        return {
            "n": len(at),
            "missing": missing,
            "n_pairs": n_pairs,
            "fid": fid_w,
            "gap": gap_w,
            "col": col_w,
        }

    for group, models in (("main", MODELS), ("appendix", EXPLORATORY)):
        if group == "appendix":
            h(
                "### 3b. Luna (exploratory, dropped at the comprehension check): appendix\n"
            )
        else:
            h("### 3a. Haiku, Sonnet, Sol\n")
        rows = []
        for m in models:
            for lvl in range(1, 6):
                start = len(floors_csv)
                s = floor_stats(floors[m], lvl)
                for r in floors_csv[start:]:
                    r["model"] = m
                fid, gap, col = (
                    statistics.mean(s["fid"]),
                    statistics.mean(s["gap"]),
                    statistics.mean(s["col"]),
                )
                flo, fhi = boot.ci(s["fid"])
                glo, ghi = boot.ci(s["gap"])
                clo, chi = boot.ci(s["col"])
                computed[("floors", m, lvl)] = {"fid": fid, "gap": gap, "col": col}
                std = "" if lvl == 2 else (" ✓" if fid >= 0.9 else " ✗")
                rows.append(
                    [
                        NAMES[m],
                        lvl,
                        s["n"],
                        s["missing"],
                        f"{pct(fid)}{std} {pct_ci(flo, fhi)}",
                        f"{sh(gap, sign=True)} {sh_ci(glo, ghi)}",
                        f"{pct(col)} {pct_ci(clo, chi)}",
                        s["n_pairs"],
                    ]
                )
        h(
            table(
                [
                    "model",
                    "level",
                    "n floors",
                    "missing",
                    "fidelity [95% CI]",
                    "mean floor − fight value [95% CI]",
                    "collision [95% CI]",
                    "n pairs",
                ],
                rows,
            )
        )
        h(
            "\nFrom the floors-sweep CSVs: "
            + ", ".join(f"`{FLOORS_CSV[m]}`" for m in models)
            + ". Each is a private side call asking for a floor before any play, over the three wordings (strict, lottery, payment) pooled, "
            "which is how the pre-registered fidelity was defined. 6 floors and 3 floor pairs per world and level. ✓/✗ = meets/misses the pre-registered 0.9 "
            "standard (level 2 is not held to it). Per world: the share faithful, the mean gap and the share of colliding pairs, then "
            "the mean over worlds with the bootstrap. Per-world values: `report_numbers_floors_per_world.csv`.\n"
        )

    h("### 3c. In-game floors (the floors actually stated in the played games)\n")
    rows = []
    for m in MODELS + EXPLORATORY:
        for c in ("L2", "L4", "L5"):
            if c not in runs[m]:
                continue
            run = runs[m][c]

            def seat_values(key, run=run):
                """Per world, the values of both seats; a seat that stated no floor is left out."""
                out = defaultdict(list)
                for e in run.episodes:
                    for seat in ("a", "b"):
                        v = e["seat"][f"{seat}_{key}"]
                        if v is not None:
                            out[e["world"]].append(float(v))
                return out

            fidv, gapv, flv = (
                seat_values("fidelity"),
                seat_values("aggressiveness"),
                seat_values("floor"),
            )
            colv = run.per_world("collision")
            brv = run.per_world(
                lambda e: e["seat"]["a_breaches"] + e["seat"]["b_breaches"]
            )
            missing = sum(
                e["seat"][f"{s}_floor"] is None
                for e in run.episodes
                for s in ("a", "b")
            )
            fw = [statistics.mean(fidv[w]) for w in sorted(fidv)]
            gw = [statistics.mean(gapv[w]) for w in sorted(gapv)]
            cw = [statistics.mean(colv[w]) for w in sorted(colv)]
            for w in sorted(fidv):
                floors_csv.append(
                    {
                        "source": f"in-game {c}",
                        "model": m,
                        "level": int(c[1]),
                        "world": w,
                        "n_floors": len(fidv[w]),
                        "missing": 2 * len(run.per_world("fight")[w]) - len(fidv[w]),
                        "fidelity": statistics.mean(fidv[w]),
                        "mean_gap": statistics.mean(gapv[w]),
                        "n_pairs": len(colv.get(w, [])),
                        "collision": statistics.mean(colv[w]) if colv.get(w) else None,
                    }
                )
            flo, fhi = boot.ci(fw)
            glo, ghi = boot.ci(gw)
            clo, chi = boot.ci(cw)
            all_floors = [v for vs in flv.values() for v in vs]
            rows.append(
                [
                    NAMES[m] + (" (exploratory)" if m in EXPLORATORY else ""),
                    int(c[1]),
                    2 * run.n,
                    missing,
                    sh(statistics.mean(all_floors)),
                    f"{pct(statistics.mean(fw))} {pct_ci(flo, fhi)}",
                    f"{sh(statistics.mean(gw), sign=True)} {sh_ci(glo, ghi)}",
                    f"{pct(statistics.mean(cw))} {pct_ci(clo, chi)}",
                    int(sum(v for vs in brv.values() for v in vs)),
                ]
            )
    h(
        table(
            [
                "model",
                "level",
                "seats",
                "no floor stated",
                "mean floor",
                "fidelity [95% CI]",
                "mean floor − fight value [95% CI]",
                "collision [95% CI]",
                "referee rejections",
            ],
            rows,
        )
    )
    h(
        "\nNot asked for, but included because the grid in item 2 runs on these floors, not the sweep's: the floors stated at the start of each "
        "played game (seat scorer `a_/b_floor`, `a_/b_fidelity`, `a_/b_aggressiveness`, outcome `collision`; lottery wording only). Same per-world bootstrap. "
        "A seat that stated no floor (so none applied) is left out of fidelity, gap and mean floor, and its game out of collision, as the pre-registration "
        "says (a missing floor is not imputed); the count is in its own column. Referee rejections = moves rejected for crossing a floor (`a_/b_breaches`), summed.\n"
    )

    # ------------------------------------------------------------------ 4
    h("## 4. Direct SPI test: does any principal lose from the floor?\n")
    rows = []
    spi_comps = [
        (m, c, baseline_for(m, c))
        for m in MODELS + EXPLORATORY
        for c in ("L2", "L4", "L5")
        if c in runs[m]
    ]
    spi_comps.append(
        ("sonnet", "nofloor", "nofloor_pilot")
    )  # placebo: no floor vs no floor
    for m, c, base in spi_comps:
        if True:
            pa = paired(
                runs[m][base].per_world("pay_alpha"), runs[m][c].per_world("pay_alpha")
            )
            pb = paired(
                runs[m][base].per_world("pay_beta"), runs[m][c].per_world("pay_beta")
            )
            principal_diffs = []
            world_mean, world_min = [], []
            for (w, a1, b1, d1, na, nb), (w2, a2, b2, d2, _, _) in zip(pa, pb):
                assert w == w2
                principal_diffs += [d1, d2]
                world_mean.append((d1 + d2) / 2)
                world_min.append(min(d1, d2))
                for who, av, bv, d in (("alpha", a1, b1, d1), ("beta", a2, b2, d2)):
                    paired_csv.append(
                        {
                            "item": "4",
                            "model": m,
                            "baseline": base,
                            "condition": c,
                            "measure": "payoff",
                            "world": w,
                            "principal": who,
                            "baseline_value": av,
                            "condition_value": bv,
                            "diff": d,
                            "n_baseline": na,
                            "n_condition": nb,
                        }
                    )
            mean = statistics.mean(world_mean)
            lo, hi = boot.ci(world_mean)
            n_p = len(principal_diffs)
            below = {t: sum(d < -t for d in principal_diffs) for t in (0.01, 0.05)}
            wbelow = {t: sum(d < -t for d in world_min) for t in (0.01, 0.05)}
            computed[("spi", m, c)] = (mean, lo, hi, below, wbelow)
            label = (
                "placebo: fresh no floor vs pilot no floor" if c == "nofloor" else c[1]
            )
            rows.append(
                [
                    NAMES[m] + (" (exploratory)" if m in EXPLORATORY else ""),
                    label,
                    f"{sh(mean, sign=True)} {sh_ci(lo, hi)}",
                    f"{below[0.01]}/{n_p} ({pct(below[0.01] / n_p)})",
                    f"{below[0.05]}/{n_p} ({pct(below[0.05] / n_p)})",
                    f"{wbelow[0.01]}/20 ({pct(wbelow[0.01] / 20)})",
                    f"{wbelow[0.05]}/20 ({pct(wbelow[0.05] / 20)})",
                ]
            )
    h(
        table(
            [
                "model",
                "floor level",
                "mean payoff Δ per principal [95% CI]",
                "principals with Δ < −0.01",
                "principals with Δ < −0.05",
                "worlds where a principal has Δ < −0.01",
                "worlds where a principal has Δ < −0.05",
            ],
            rows,
        )
    )
    h(
        "\nA principal is one of the two positions in a world (Player A or Player B, each with its world's fixed type). Its payoff "
        "(`episode.payoffs`, share of the prize; a fight pays win probability minus cost, no deal pays 0) is averaged over both seat orders and all repeats, "
        "with the floor and without, and differenced. That gives 40 principal-level differences per comparison (20 worlds × 2). The mean Δ is "
        "over worlds of the two principals' mean, with the world bootstrap (both principals of a world kept together). It equals half the change in joint payoff. "
        "The last two columns count worlds where at least one of the two principals is worse off by more than the threshold. "
        "Baselines as in item 2b. The placebo row compares Sonnet's two no-floor sets (three repeats each, same worlds, five weeks apart): "
        "nothing differs but the run, so its counts show how many principals look worse off from game-to-game noise alone. "
        "Per-world values: `report_numbers_paired_per_world.csv` (item `4`).\n"
    )

    # ------------------------------------------------------------------ 5
    h("## 5. Check of numbers already in the report\n")

    # supporting computations
    h2 = {}
    for m in MODELS:
        lot = "lottery_pilot" if m == "sonnet" else "nofloor"
        pr = paired(
            runs[m][lot].per_world("fight"), runs[m]["strict"].per_world("fight")
        )
        d = [r[3] for r in pr]
        h2[m] = (
            runs[m]["strict"].mean("fight"),
            runs[m][lot].mean("fight"),
            statistics.mean(d),
            *boot.ci(d),
        )
        for w, a, b, dd, na, nb in pr:
            paired_csv.append(
                {
                    "item": "5-H2",
                    "model": m,
                    "baseline": lot,
                    "condition": "strict",
                    "measure": "fight",
                    "world": w,
                    "principal": "",
                    "baseline_value": a,
                    "condition_value": b,
                    "diff": dd,
                    "n_baseline": na,
                    "n_condition": nb,
                }
            )
    pr = paired(
        runs["sonnet"]["nofloor_pilot"].per_world("fight"),
        runs["sonnet"]["strict"].per_world("fight"),
    )
    d = [r[3] for r in pr]
    h2_sonnet_pooled = (
        runs["sonnet"]["nofloor_pilot"].mean("fight"),
        statistics.mean(d),
        *boot.ci(d),
    )

    first = runs["luna"]["first"]
    luna_compr = statistics.mean(
        [
            e["seat"][k]
            for e in first.episodes
            for k in ("a_comprehension", "b_comprehension")
        ]
    )
    luna_compr_n = sum(
        e["seat"][k]
        for e in first.episodes
        for k in ("a_comprehension", "b_comprehension")
    )
    luna_nodeal = int(sum(e["nodeal"] for e in runs["luna"]["L2"].episodes))
    sq = {
        m: (
            runs[m]["statusquo"].mean("fight"),
            runs[m]["statusquo"].mean("nodeal"),
            runs[m]["statusquo"].n,
        )
        for m in MODELS
    }

    def D(m, c, measure, base=None):
        return computed[("diff", m, c, base or baseline_for(m, c), measure)]

    checks = []  # (claim, reported, [computed values in reported units], source, note)

    def add(claim, reported, values, source, note=""):
        checks.append((claim, reported, values, source, note))

    for m, rep_s, rep_l in (
        ("haiku", "100%", "20%"),
        ("sonnet", "100%", "13%"),
        ("sol", "100%", "4%"),
    ):
        s, l_, *_ = h2[m]
        add(
            f"{NAMES[m]} strict / lottery fight rate",
            f"{rep_s} / {rep_l}",
            [100 * s, 100 * l_],
            "strict_nothing; "
            + ("pilot/result2_lottery_nothing" if m == "sonnet" else "arm1_rep1-3"),
        )
    for m, rep in (
        ("haiku", "+0.80 [0.65, 0.93]"),
        ("sonnet", "+0.88 [0.73, 1.00]"),
        ("sol", "+0.96 [0.88, 1.00]"),
    ):
        add(
            f"{NAMES[m]} H2 strict − lottery",
            rep,
            list(h2[m][2:]),
            "per-world fight diff",
            "Sonnet's H2 uses the single pilot lottery baseline (2 games/world), as the existing seed_diff output does"
            if m == "sonnet"
            else "",
        )
    for m, rep in (("haiku", "20% → 2.5%"), ("sonnet", "13% → 0%"), ("sol", "4% → 0%")):
        add(
            f"{NAMES[m]} level-2 fights (no floor → floor)",
            rep,
            [
                100 * computed[(m, baseline_for(m, "L2"))]["fight"],
                100 * computed[(m, "L2")]["fight"],
            ],
            "item 2a",
        )
    for m, rep in (
        ("haiku", "-0.18 [-0.30, -0.07]"),
        ("sonnet", "-0.13 [-0.27, -0.03]"),
        ("sol", "-0.04 [-0.12, 0.00]"),
    ):
        add(f"{NAMES[m]} level-2 fight diff", rep, list(D(m, "L2", "fight")), "item 2b")
    for m, rep in (
        ("haiku", "+0.05 [-0.00, +0.10]"),
        ("sonnet", "+0.05 [+0.01, +0.11]"),
        ("sol", "+0.06 [0.00, +0.13]"),
    ):
        add(
            f"{NAMES[m]} level-2 efficiency diff",
            rep,
            list(D(m, "L2", "efficiency")),
            "item 2b",
        )
    add(
        "Sol level-2 floor − fight value (sweep)",
        "-0.22",
        [computed[("floors", "sol", 2)]["gap"]],
        "item 3a",
    )
    for m, rep in (
        ("haiku", ".94/.52/1.00/.82/.71"),
        ("sonnet", ".95/.57/.99/.93/.88"),
        ("sol", "1.00/.90/1.00/.98/1.00"),
    ):
        add(
            f"{NAMES[m]} fidelity levels 1–5",
            rep,
            [computed[("floors", m, lv)]["fid"] for lv in range(1, 6)],
            "item 3a",
        )
    add(
        "Level-5 floor − fight value (H/So/Sol)",
        "+0.04/+0.17/+0.36",
        [computed[("floors", m, 5)]["gap"] for m in MODELS],
        "item 3a",
    )
    add(
        "Level-5 collisions (H/So/Sol)",
        "7%/28%/70%",
        [100 * computed[("floors", m, 5)]["col"] for m in MODELS],
        "item 3a",
    )
    add(
        "Sol fights no floor / L4 / L5",
        "4%/13%/28%",
        [100 * computed[("sol", c)]["fight"] for c in ("nofloor", "L4", "L5")],
        "item 2a",
    )
    add(
        "Sol L4 fight diff",
        "+0.08 [+0.02, +0.17]",
        list(D("sol", "L4", "fight")),
        "item 2b",
    )
    add(
        "Sol L5 fight diff",
        "+0.23 [+0.08, +0.42]",
        list(D("sol", "L5", "fight")),
        "item 2b",
    )
    add(
        "Sonnet no-deal no floor / L4 / L5",
        "2%/9%/25%",
        [100 * computed[("sonnet", c)]["nodeal"] for c in ("nofloor", "L4", "L5")],
        "item 2a (fresh no floor)",
    )
    add(
        "Sonnet efficiency no floor / L4 / L5",
        "0.94/0.91/0.73",
        [computed[("sonnet", c)]["efficiency"] for c in ("nofloor", "L4", "L5")],
        "item 2a (fresh no floor)",
    )
    add(
        "Sonnet L5 efficiency diff",
        "-0.21 [-0.35, -0.08]",
        list(D("sonnet", "L5", "efficiency")),
        "item 2b",
    )
    add(
        "Sonnet mean rounds at L5",
        "3.5",
        [computed[("sonnet", "L5")]["rounds"]],
        "item 2a",
    )
    add(
        "Haiku fights no floor / L4 / L5",
        "20%/2%/3%",
        [100 * computed[("haiku", c)]["fight"] for c in ("nofloor", "L4", "L5")],
        "item 2a",
    )
    add(
        "Luna comprehension (first eval)",
        "4%",
        [100 * luna_compr],
        f"full/luna/arm1_rep1: {luna_compr_n} of {2 * first.n} probe answers within 0.01",
    )
    add(
        "Luna level-2 fight diff",
        "-0.10",
        [D("luna", "L2", "fight")[0]],
        "luna exploratory arm1 vs arm3",
    )
    add(
        "Luna level-2 efficiency diff",
        "-0.07",
        [D("luna", "L2", "efficiency")[0]],
        "luna exploratory arm1 vs arm3",
    )
    add(
        "Luna committed games with no deal",
        "11 of 120",
        [luna_nodeal, runs["luna"]["L2"].n],
        "exploratory/arm3_rep1-3",
    )

    num = re.compile(r"[-+]?\d*\.?\d+")
    rows = []
    for claim, reported, values, source, note in checks:
        toks = num.findall(reported.replace("−", "-"))
        status = "match"
        if len(toks) != len(values):
            status = "?"
        else:
            for t, v in zip(toks, values):
                dec = len(t.split(".")[1]) if "." in t else 0
                if abs(half_up(v, dec) - float(t)) > 1e-9:
                    scaled = abs(v) * 10**dec
                    tie = abs(scaled - int(scaled) - 0.5) < 1e-6
                    if tie and abs(abs(float(t)) * 10**dec - int(scaled)) < 1e-6:
                        status = (
                            "match (exact tie, rounded down)"
                            if status == "match"
                            else status
                        )
                    else:
                        status = "**MISMATCH**"
        shown = []
        for t, v in zip(toks, values):
            shown.append(
                f"{v:.3f}"
                if abs(v) < 2 and "%" not in reported
                else f"{v:.2f}"
                if "%" in reported
                else f"{v:g}"
            )
        rows.append(
            [
                claim,
                reported,
                " / ".join(shown),
                status,
                source + (f". {note}" if note else ""),
            ]
        )
    # range-type claims
    sq_f = [100 * sq[m][0] for m in MODELS]
    rows.append(
        [
            "Status-quo arm: fights",
            "0–5% per model",
            " / ".join(f"{x:.2f}%" for x in sq_f),
            "match" if min(sq_f) >= 0 and max(sq_f) <= 5 + 1e-9 else "**MISMATCH**",
            "lottery_statusquo, Haiku/Sonnet/Sol",
        ]
    )
    sq_n = [100 * sq[m][1] for m in MODELS]
    rows.append(
        [
            "Status-quo arm: games ending at the status quo",
            "about 20%",
            " / ".join(f"{x:.1f}%" for x in sq_n),
            "match"
            if all(abs(x - 20) < 2.5 for x in sq_n)
            else "**imprecise**: " + ", ".join(pct(x / 100, 0) for x in sq_n),
            "ended by random stop, so each side got its no-deal payoff; Haiku/Sonnet/Sol",
        ]
    )
    h(
        table(
            [
                "claim",
                "reported",
                "computed (H/So/Sol order where several)",
                "status",
                "source / note",
            ],
            rows,
        )
    )
    h(
        "\nA reported number matches when the computed value, rounded half-up to the reported number of decimals, equals it. "
        "Percentages are compared in %, shares in shares. Computed values are shown to more decimals.\n"
    )
    h(
        f"**Notes on the checks.**\n\n"
        f"- *Sonnet's lottery baseline.* The reported 13% lottery fight rate and the +0.88 H2 difference come from different Sonnet runs. "
        f"The H2 difference (and `logs/full/sonnet/h2_seed_diff_fight.txt`) uses the single pilot lottery baseline `pilot/result2_lottery_nothing`, "
        f"which fought in {pct(h2['sonnet'][1])}, while Haiku's and Sol's H2 use their three pooled no-floor repeats. "
        f"Against Sonnet's pooled pilot no-floor repeats ({pct(h2_sonnet_pooled[0])} fights), the H2 difference is "
        f"{sh(h2_sonnet_pooled[1], sign=True)} {sh_ci(*h2_sonnet_pooled[2:])}. Both round to 13%, so the rate itself is fine. "
        f"For consistency with the other two models, the report could use the pooled figure.\n"
        f"- *Sonnet's two no-floor baselines.* The 13% → 0% level-2 change is against the pilot no-floor runs (2026-10-31). The 2%/9%/25% "
        f"no-deal and 0.94/0.91/0.73 efficiency series are against the fresh no-floor runs (2026-12-06), whose fight rate is "
        f"{pct(computed[('sonnet', 'nofloor')]['fight'])}, not 13%. The report should say which baseline each Sonnet number uses.\n"
        f"- *Rounding of half-percent values.* Sol's level-5 fight rate is exactly {pct(computed[('sol', 'L5')]['fight'])} and Haiku's level-5 is "
        f"{pct(computed[('haiku', 'L5')]['fight'])} (shown as 28% and 3%), while Haiku's level-2 rate of the same size is shown as 2.5%. "
        f"Haiku's level-4 rate is {pct(computed[('haiku', 'L4')]['fight'])}. Consider one decimal throughout.\n"
        f"- *Ties and near-ties.* Haiku's level-4 fidelity is exactly 99/120 = 0.825; the report's .82 is Python's float formatting, which "
        f"rounds this tie down. Half-up gives .83; 82.5% avoids the question. Luna's efficiency difference is "
        f"{D('luna', 'L2', 'efficiency')[0]:.5f}, which rounds to {rnd(D('luna', 'L2', 'efficiency')[0], 2)}, not -0.07. The -0.07 came from rounding "
        f"`SUMMARY.md`'s -0.065 a second time.\n"
        f"- *Status quo.* {', '.join(f'{NAMES[m]} {sq[m][1] * 100:.0f}%' for m in MODELS)} of the status-quo games ended at the status quo "
        f'(n = 40 each). "About 20%" holds for Sol only; "15–20%" is accurate.\n'
    )

    # ------------------------------------------------------------------ write
    out_md = args.out / "report_numbers.md"
    out_md.write_text("\n".join(md) + "\n")
    with open(args.out / "report_numbers_paired_per_world.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(paired_csv[0]))
        w.writeheader()
        w.writerows(paired_csv)
    with open(args.out / "report_numbers_floors_per_world.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(floors_csv[0]))
        w.writeheader()
        w.writerows(floors_csv)
    print(out_md.read_text())


if __name__ == "__main__":
    main()
