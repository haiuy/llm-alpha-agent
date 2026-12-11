"""Simulation backends.

`AceBrainBackend` wraps WorldQuant's `ace_lib` (kept OUTSIDE this repo; point
`brain.ace_lib_dir` at it). `MockBrainBackend` is a deterministic stand-in used for tests
and for running the agent without BRAIN credentials.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

import pandas as pd

from .config import BrainConfig, SimSettings
from .validator import ExpressionValidator, OperatorSpec

log = logging.getLogger(__name__)

METRIC_KEYS = ["sharpe", "fitness", "turnover", "returns", "drawdown", "margin", "long_count", "short_count"]


@dataclass
class SimRequest:
    expression: str
    settings: SimSettings


@dataclass
class SimResult:
    expression: str
    settings: dict
    status: str  # "ok" | "error"
    alpha_id: Optional[str] = None
    error: Optional[str] = None
    metrics: dict = field(default_factory=dict)
    checks: list[dict] = field(default_factory=list)  # {name, result, limit, value}

    @property
    def failed_checks(self) -> list[str]:
        return [c["name"] for c in self.checks if c.get("result") == "FAIL"]

    def to_dict(self) -> dict:
        return asdict(self)


class BrainBackend(Protocol):
    def operators(self) -> list[OperatorSpec]: ...

    def datafields(self) -> pd.DataFrame: ...

    def simulate(self, requests: list[SimRequest]) -> list[SimResult]: ...


FIELD_COLUMNS = ["id", "description", "type", "coverage", "alphaCount", "dataset_id"]


def _snake(name: str) -> str:
    import re

    return re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()


# --------------------------------------------------------------------------- ace backend

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def find_ace_dir(ace_lib_dir: str) -> Path:
    """Locate the folder holding ace_lib.py.

    A relative path is tried against the current directory first, then against the project
    root, so the CLI works no matter where it is launched from.
    """
    p = Path(ace_lib_dir).expanduser()
    candidates = [p] if p.is_absolute() else [Path.cwd() / p, PROJECT_ROOT / p]
    for c in candidates:
        if (c / "ace_lib.py").exists():
            return c.resolve()
    tried = "\n  ".join(str(c.resolve()) for c in candidates)
    raise FileNotFoundError(
        f"ace_lib.py not found. Looked in:\n  {tried}\n"
        "Set brain.ace_lib_dir in the YAML config to the folder that contains ace_lib.py "
        "(or use --backend mock to run without BRAIN)."
    )


def load_ace_lib(ace_lib_dir: str):
    ace_dir = find_ace_dir(ace_lib_dir)
    if str(ace_dir) not in sys.path:
        sys.path.insert(0, str(ace_dir))
    try:
        import ace_lib  # provided by WorldQuant, not in this repo
    except ModuleNotFoundError as e:
        raise RuntimeError(
            f"ace_lib.py was found in {ace_dir} but needs a package that is not installed: '{e.name}'. "
            f"Run: pip install {e.name}"
        ) from e
    return ace_lib


class AceBrainBackend:
    def __init__(self, cfg: BrainConfig, session: Any = None, ace_module: Any = None):
        self.cfg = cfg
        self.ace = ace_module if ace_module is not None else load_ace_lib(cfg.ace_lib_dir)
        self.s = session if session is not None else self.ace.start_session()
        self.cache = Path(cfg.cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self._ops: Optional[list[OperatorSpec]] = None
        self._fields: Optional[pd.DataFrame] = None

    # ---- reference data (cached on disk: these rarely change and are slow to page through)
    def operators(self) -> list[OperatorSpec]:
        if self._ops is None:
            path = self.cache / "operators.json"
            if path.exists():
                rows = json.loads(path.read_text(encoding="utf-8"))
            else:
                df = self.ace.get_operators(self.s)
                df = df[df["scope"] == "REGULAR"].drop_duplicates("name")
                rows = df[["name", "category", "definition", "description"]].fillna("").to_dict("records")
                path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            self._ops = [OperatorSpec.from_definition(**r) for r in rows]
        return self._ops

    def datafields(self) -> pd.DataFrame:
        if self._fields is None:
            st = self.cfg.settings
            frames = []
            for ds in self.cfg.dataset_ids:
                path = self.cache / f"fields_{st.region}_{st.universe}_d{st.delay}_{ds}_{self.cfg.data_type}.csv"
                if path.exists():
                    df = pd.read_csv(path)
                else:
                    df = self.ace.get_datafields(
                        self.s, region=st.region, delay=st.delay, universe=st.universe,
                        dataset_id=ds, data_type=self.cfg.data_type,
                    )
                    if df.empty:
                        log.warning("no fields for dataset %s", ds)
                        continue
                    if "dataset_id" not in df.columns:
                        df["dataset_id"] = ds
                    df = df[[c for c in FIELD_COLUMNS if c in df.columns]]
                    df.to_csv(path, index=False)
                frames.append(df)
            self._fields = (
                pd.concat(frames, ignore_index=True).drop_duplicates("id") if frames else pd.DataFrame(columns=FIELD_COLUMNS)
            )
        return self._fields

    # ---- simulation
    def simulate(self, requests: list[SimRequest]) -> list[SimResult]:
        workers = max(1, min(self.cfg.concurrent_simulations, 8))
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(self._simulate_one, requests))

    def _simulate_one(self, req: SimRequest) -> SimResult:
        st = req.settings
        data = self.ace.generate_alpha(
            regular=req.expression, region=st.region, universe=st.universe, delay=st.delay, decay=st.decay,
            neutralization=st.neutralization, truncation=st.truncation, pasteurization=st.pasteurization,
            test_period=st.test_period, nan_handling=st.nan_handling, max_trade=st.max_trade,
        )
        base = dict(expression=req.expression, settings=st.model_dump())
        try:
            s = self.ace.check_session_and_relogin(self.s)
            resp = self.ace.start_simulation(s, data)
            if resp.status_code // 100 != 2:
                return SimResult(**base, status="error", error=_short(resp.text))
            alpha_id, err = self._poll(s, resp.headers["Location"])
            if err:
                return SimResult(**base, status="error", error=err)
            stats = self.ace.get_specified_alpha_stats(s, alpha_id, data)
        except Exception as e:  # network hiccups etc. are reported to the agent, not raised
            log.exception("simulation failed")
            return SimResult(**base, status="error", error=f"{type(e).__name__}: {_short(str(e))}")

        metrics, checks = {}, []
        if stats.get("is_stats") is not None and len(stats["is_stats"]):
            row = stats["is_stats"].iloc[0].to_dict()
            row = {_snake(k): v for k, v in row.items()}
            metrics = {k: _num(row.get(k)) for k in METRIC_KEYS if k in row}
        if stats.get("is_tests") is not None and len(stats["is_tests"]):
            for r in stats["is_tests"].to_dict("records"):
                checks.append({k: _num(r.get(k)) if k in ("limit", "value") else r.get(k) for k in ("name", "result", "limit", "value")})
        return SimResult(**base, status="ok", alpha_id=alpha_id, metrics=metrics, checks=checks)

    @staticmethod
    def _poll(s, url: str, max_http_retries: int = 3) -> tuple[Optional[str], Optional[str]]:
        retries = 0
        while True:
            r = s.get(url)
            if r.status_code // 100 != 2:
                retries += 1
                if retries > max_http_retries:
                    return None, f"progress endpoint returned HTTP {r.status_code}"
                time.sleep(30)
                continue
            retry_after = float(r.headers.get("Retry-After", 0) or 0)
            if retry_after > 0:
                time.sleep(retry_after)
                continue
            j = r.json()
            if j.get("status", "ERROR") == "ERROR" or not j.get("alpha"):
                # BRAIN puts the compiler / runtime error in `message`; it is the most useful
                # thing we can hand back to the LLM.
                return None, _short(j.get("message") or json.dumps(j))
            return j["alpha"], None


def _short(text: str, n: int = 400) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + "..."


def _num(v):
    try:
        f = float(v)
        return None if math.isnan(f) else round(f, 4)
    except (TypeError, ValueError):
        return v


# --------------------------------------------------------------------------- mock backend

_MOCK_OPERATORS = [
    ("abs", "Arithmetic", "abs(x)"), ("log", "Arithmetic", "log(x)"), ("sign", "Arithmetic", "sign(x)"),
    ("add", "Arithmetic", "add(x, y, filter = false)"), ("subtract", "Arithmetic", "subtract(x, y, filter=false)"),
    ("multiply", "Arithmetic", "multiply(x ,y, ... , filter=false)"), ("divide", "Arithmetic", "divide(x, y)"),
    ("power", "Arithmetic", "power(x, y)"), ("signed_power", "Arithmetic", "signed_power(x, y)"),
    ("if_else", "Logical", "if_else(input1, input2, input 3)"),
    ("rank", "Cross Sectional", "rank(x, rate=2)"), ("zscore", "Cross Sectional", "zscore(x)"),
    ("scale", "Cross Sectional", "scale(x, scale=1, longscale=1, shortscale=1)"),
    ("winsorize", "Cross Sectional", "winsorize(x, std=4)"), ("normalize", "Cross Sectional", "normalize(x, useStd = false, limit = 0.0)"),
    ("quantile", "Cross Sectional", "quantile(x, driver = gaussian, sigma = 1.0)"),
    ("ts_mean", "Time Series", "ts_mean(x, d)"), ("ts_std_dev", "Time Series", "ts_std_dev(x, d)"),
    ("ts_delta", "Time Series", "ts_delta(x, d)"), ("ts_rank", "Time Series", "ts_rank(x, d, constant = 0)"),
    ("ts_zscore", "Time Series", "ts_zscore(x, d)"), ("ts_ir", "Time Series", "ts_ir(x, d)"),
    ("ts_corr", "Time Series", "ts_corr(x, y, d)"), ("ts_backfill", "Time Series", "ts_backfill(x,lookback = d, k=1)"),
    ("ts_regression", "Time Series", "ts_regression(y, x, d, lag = 0, rettype = 0)"),
    ("ts_min_max_diff", "Time Series", "ts_min_max_diff(x, d, f = 0.5)"), ("ts_decay_linear", "Time Series", "ts_decay_linear(x, d, dense = false)"),
    ("ts_av_diff", "Time Series", "ts_av_diff(x, d)"), ("ts_scale", "Time Series", "ts_scale(x, d, constant = 0)"),
    ("ts_step", "Time Series", "ts_step(1)"), ("ts_entropy", "Time Series", "ts_entropy(x, d)"),
    ("ts_vector_neut", "Time Series", "ts_vector_neut(x, y, d)"), ("ts_quantile", "Time Series", "ts_quantile(x,d, driver=\"gaussian\" )"),
    ("group_rank", "Group", "group_rank(x, group)"), ("group_neutralize", "Group", "group_neutralize(x, group)"),
    ("group_zscore", "Group", "group_zscore(x, group)"), ("group_mean", "Group", "group_mean(x, weight, group)"),
    ("group_backfill", "Group", "group_backfill(x, group, d, std = 4.0)"),
    ("vec_avg", "Vector", "vec_avg(x)"), ("vec_sum", "Vector", "vec_sum(x)"), ("vec_max", "Vector", "vec_max(x)"),
    ("trade_when", "Transformational", "trade_when(x, y, z)"),
]

_MOCK_FIELD_TOPICS = [
    ("rev", "revenue"), ("ebitda", "EBITDA"), ("eps", "earnings per share"), ("ocf", "operating cash flow"),
    ("fcf", "free cash flow"), ("debt", "total debt"), ("assets", "total assets"), ("equity", "shareholders equity"),
    ("capex", "capital expenditure"), ("rd", "research and development expense"), ("gm", "gross margin"),
    ("roe", "return on equity"), ("roa", "return on assets"), ("bp", "book to price"), ("ep", "earnings yield E/P"),
    ("div", "dividend per share"), ("inv", "inventory"), ("ar", "accounts receivable"),
    ("est_eps", "analyst consensus EPS estimate"), ("est_rev", "analyst consensus revenue estimate"),
    ("rec", "analyst recommendation score"), ("surp", "earnings surprise"), ("short_int", "short interest ratio"),
    ("inst_own", "institutional ownership"),
]


class MockBrainBackend:
    """Deterministic fake BRAIN: same expression + settings always gives the same result."""

    def __init__(self, cfg: Optional[BrainConfig] = None, seed: int = 7):
        self.cfg = cfg or BrainConfig(backend="mock")
        self.seed = seed
        self._ops = [OperatorSpec.from_definition(n, c, d, f"{n} operator") for n, c, d in _MOCK_OPERATORS]
        rows = []
        for i, (code, desc) in enumerate(_MOCK_FIELD_TOPICS):
            for j, (suffix, horizon) in enumerate([("q", "quarterly"), ("a", "annual")]):
                h = int(hashlib.md5(f"{code}{suffix}".encode()).hexdigest(), 16)
                is_vec = code.startswith(("est_", "rec"))
                rows.append({
                    "id": f"mdl_{code}_{suffix}",
                    "description": f"{horizon.capitalize()} {desc}",
                    "type": "VECTOR" if is_vec else "MATRIX",
                    "coverage": round(0.35 + (h % 60) / 100, 2),
                    "alphaCount": h % 900,
                    "dataset_id": "mock_fundamental" if not is_vec else "mock_analyst",
                })
        self._fields = pd.DataFrame(rows)
        self.calls = 0

    def operators(self) -> list[OperatorSpec]:
        return self._ops

    def datafields(self) -> pd.DataFrame:
        return self._fields

    def simulate(self, requests: list[SimRequest]) -> list[SimResult]:
        self.calls += 1
        v = ExpressionValidator(self._ops, dict(zip(self._fields["id"], self._fields["type"])), max_fields=10, max_operators=50)
        cov = dict(zip(self._fields["id"], self._fields["coverage"]))
        out = []
        for req in requests:
            base = dict(expression=req.expression, settings=req.settings.model_dump())
            res = v.validate(req.expression)
            if not res.ok:
                out.append(SimResult(**base, status="error", error="Attempted to use unknown or invalid expression: " + res.errors[0]))
                continue
            h = hashlib.sha256(f"{self.seed}|{res.normalized}|{req.settings.neutralization}|{req.settings.decay}".encode()).digest()
            u = [b / 255 for b in h[:6]]
            sharpe = round((u[0] - 0.45) * 3.2 + (0.25 if req.settings.neutralization in ("INDUSTRY", "SUBINDUSTRY") else 0), 2)
            turnover = round(0.02 + u[1] * 0.5 / (1 + req.settings.decay / 4), 4)
            fitness = round(sharpe * math.sqrt(abs(0.08 + u[2] * 0.1) / max(turnover, 0.125)), 2)
            min_cov = min((cov.get(f, 1.0) for f in res.fields), default=1.0)
            n_names = int(50 + 2500 * min_cov * min_cov)
            conc = round(0.5 if min_cov < 0.5 else 0.02 + u[3] * 0.05, 3)
            checks = [
                {"name": "LOW_SHARPE", "result": "PASS" if sharpe >= 1.58 else "FAIL", "limit": 1.58, "value": sharpe},
                {"name": "LOW_FITNESS", "result": "PASS" if fitness >= 1.0 else "FAIL", "limit": 1.0, "value": fitness},
                {"name": "LOW_TURNOVER", "result": "PASS" if turnover >= 0.01 else "FAIL", "limit": 0.01, "value": turnover},
                {"name": "HIGH_TURNOVER", "result": "PASS" if turnover <= 0.7 else "FAIL", "limit": 0.7, "value": turnover},
                {"name": "CONCENTRATED_WEIGHT", "result": "PASS" if conc <= 0.1 else "FAIL", "limit": 0.1, "value": conc},
            ]
            metrics = {
                "sharpe": sharpe, "fitness": fitness, "turnover": turnover, "returns": round(sharpe * 0.04, 4),
                "drawdown": round(0.05 + u[4] * 0.3, 4), "margin": round(sharpe * 0.0004, 6),
                "long_count": n_names // 2, "short_count": n_names - n_names // 2,
            }
            out.append(SimResult(**base, status="ok", alpha_id=f"mock{h.hex()[:8]}", metrics=metrics, checks=checks))
        return out


def make_backend(cfg: BrainConfig, session: Any = None) -> BrainBackend:
    if cfg.backend == "mock":
        return MockBrainBackend(cfg)
    return AceBrainBackend(cfg, session=session)
