import pytest

from alpha_agent.validator import ExpressionValidator, OperatorSpec, parse

OPS = [
    OperatorSpec.from_definition(n, c, d)
    for n, c, d in [
        ("rank", "Cross Sectional", "rank(x, rate=2)"),
        ("ts_ir", "Time Series", "ts_ir(x, d)"),
        ("ts_backfill", "Time Series", "ts_backfill(x,lookback = d, k=1)"),
        ("ts_corr", "Time Series", "ts_corr(x, y, d)"),
        ("ts_step", "Time Series", "ts_step(1)"),
        ("ts_delta", "Time Series", "ts_delta(x, d)"),
        ("ts_regression", "Time Series", "ts_regression(y, x, d, lag = 0, rettype = 0)"),
        ("group_rank", "Group", "group_rank(x, group)"),
        ("group_backfill", "Group", "group_backfill(x, group, d, std = 4.0)"),
        ("vec_avg", "Vector", "vec_avg(x)"),
        ("trade_when", "Transformational", "trade_when(x, y, z)"),
        ("multiply", "Arithmetic", "multiply(x ,y, ... , filter=false)"),
    ]
]
FIELDS = {"fnd30_107cr": "VECTOR", "fnd30_event_136pr": "VECTOR", "fnd23_amav": "MATRIX", "ebitda": "MATRIX"}


@pytest.fixture
def v():
    return ExpressionValidator(OPS, FIELDS, max_fields=4, max_operators=8)


@pytest.mark.parametrize(
    "expr",
    [
        # taken from the DeepSeek notebook output
        "rank(ts_ir(ts_backfill(vec_avg(fnd30_107cr),10),20))",
        "-rank(ts_delta(ts_backfill(vec_avg(fnd30_107cr),10),20))",
        "rank(ts_corr(ts_backfill(vec_avg(fnd30_107cr),10), ts_step(1), 20))",
        "group_backfill(fnd23_amav/cap, industry, 10, std=4)",
        "a = ts_backfill(ebitda, 10); b = rank(a); group_rank(b, subindustry)",
        "trade_when(volume > adv20, rank(ebitda), -1)",
        "close > vwap ? rank(ebitda) : -rank(ebitda)",
        "rank(ts_regression(ts_backfill(ebitda,10), ts_step(1), 60, rettype=2))",
    ],
)
def test_valid(v, expr):
    r = v.validate(expr)
    assert r.ok, r.errors


def test_vector_field_needs_vector_operator(v):
    r = v.validate("rank(ts_backfill(fnd30_107cr, 10))")
    assert not r.ok
    assert "VECTOR" in r.errors[0] and "vec_avg(fnd30_107cr)" in r.errors[0]


def test_hallucinated_field_and_operator(v):
    r = v.validate("rank(ts_mean(ebitda_ttm, 20))")
    msgs = " ".join(r.errors)
    assert "unknown operator 'ts_mean'" in msgs
    assert "unknown data field 'ebitda_ttm'" in msgs and "did you mean ebitda" in msgs


def test_syntax_error_is_reported_not_raised(v):
    r = v.validate("rank(ts_ir(ebitda, 20)")
    assert not r.ok and r.errors[0].startswith("syntax error")


def test_complexity_limits(v):
    r = v.validate("rank(ebitda + close + volume + vwap + cap)")
    assert any("too many data fields" in e for e in r.errors)
    deep = "rank(" * 9 + "ebitda" + ")" * 9
    assert any("too many operators" in e for e in v.validate(deep).errors)


def test_group_fields_do_not_count_as_data_fields(v):
    r = v.validate("group_rank(ebitda, industry)")
    assert r.ok and r.fields == ["ebitda"]


def test_arity_warning(v):
    r = v.validate("ts_corr(ebitda, close)")
    assert r.ok and r.warnings


def test_parse_kwargs_after_positional_only():
    with pytest.raises(Exception):
        parse("rank(rate=2, ebitda)")
