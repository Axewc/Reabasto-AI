"""Numeric guardrail: every number an explanation quotes must come from the proposal.

The model never does math, so a number in the text that is not in the payload (within
rounding) is either a hallucination or a computation, and both are rejected.

Extraction rules
----------------
* ``1,234.5`` / ``1 234`` (space or narrow no-break space): thousands separators.
  A space-grouped token is ambiguous ("8 100" may be two numbers), so it passes if
  either the merged value or every part is supported.
* ``37,5`` (comma followed by 1-2 digits): Spanish decimal comma, tolerated.
* ``12%``: supported if 12 or 0.12 is in the payload.
* Signs are parsed but compared by absolute value: factor contributions are stored as
  absolute units with a separate ``direccion``, so "-3.2" for a factor that lowers the
  forecast quotes the payload faithfully.
* Not checked (masked before extraction): quantile labels (``P50``, ``q90``,
  ``percentil 90``), ordinals (``1er``, ``3°``), list markers at the start of a factor
  (``1.``, ``2)``), any digit glued to a letter or underscore (``lag_7``, ``SKU123``),
  and dates, which are validated separately against ``fecha``.

Rounding tolerance: a number written with ``d`` decimals matches a payload value ``x`` if
it is ``x`` rounded to ``d`` decimals (half a unit of the last written digit), so 37.46
may be written 37.5 or 37 but not 38.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

from reabasto.domain import Explicacion, Proposal, RiskLevel, risk_level

# The rule lives in the domain; kept here under its old name for callers and tests.
expected_risk = risk_level


def proposal_risk(proposal: Proposal) -> RiskLevel:
    return proposal.nivel_riesgo


# --- extraction -----------------------------------------------------------------------

_SPACES = " \u00a0\u202f"
_ISO_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_DMY_DATE = re.compile(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{2,4})(?!\d)")
_MASKS = (
    re.compile(r"(?i)\b(?:percentil(?:es)?|cuantil(?:es)?)\s+\d{1,2}\b"),
    re.compile(r"(?i)(?<![\w.,])[pq]\s?\d{1,2}(?![\d.,]\d)"),
    re.compile(r"(?i)(?<![\w.,])\d{1,2}(?:er|ero|era|ro|ra|do|da|to|ta|vo|va|no|na|mo|ma)\b"),
    re.compile(r"(?<![\w.,])\d{1,2}\s?[°ºª]"),
    re.compile(r"[^\W\d]\w*\d\w*|\d+[^\W\d]\w*"),  # digits glued to letters: lag_7, 3x
)
_LIST_MARKER = re.compile(r"^\s*\d{1,2}[.)]\s+")

_NUMBER = re.compile(
    r"(?<![\w.,])"
    r"(?P<sign>[+\-\u2212]?)"
    r"(?P<body>"
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"  # 1,234.5
    rf"|\d{{1,3}}(?:[{_SPACES}]\d{{3}})+(?![.,]\d)"  # 1 234 (ambiguous, see below)
    r"|\d+\.\d+"  # 37.46
    r"|\d+,\d{1,2}(?!\d)"  # 37,5 (decimal comma)
    r"|\d+"
    r")"
    r"(?P<pct>\s?%)?"
)


@dataclass(frozen=True)
class NumberMention:
    """A number found in the text and the readings that would make it valid."""

    text: str
    readings: tuple[tuple[float, ...], ...]  # any reading fully supported -> valid
    decimals: int
    percent: bool = False


def _mask(text: str, pattern: re.Pattern[str]) -> str:
    return pattern.sub(lambda m: " " * len(m.group(0)), text)


def _parse_body(body: str) -> tuple[tuple[tuple[float, ...], ...], int]:
    if any(s in body for s in _SPACES) and "," not in body and "." not in body:
        parts = re.split(f"[{_SPACES}]", body)
        merged = float("".join(parts))
        return ((merged,), tuple(float(p) for p in parts)), 0
    if re.fullmatch(r"\d+,\d{1,2}", body):  # decimal comma
        whole, frac = body.split(",")
        return ((float(f"{whole}.{frac}"),),), len(frac)
    clean = body.replace(",", "")
    decimals = len(clean.split(".")[1]) if "." in clean else 0
    return ((float(clean),),), decimals


def extract_dates(text: str) -> list[tuple[str, date | None]]:
    """Dates written as ISO or d/m/y; ``None`` when the text is not a valid date."""
    found: list[tuple[str, date | None]] = []
    for m in _ISO_DATE.finditer(text):
        found.append((m.group(0), _safe_date(int(m[1]), int(m[2]), int(m[3]))))
    for m in _DMY_DATE.finditer(text):
        year = int(m[3]) + (2000 if len(m[3]) == 2 else 0)
        found.append((m.group(0), _safe_date(year, int(m[2]), int(m[1]))))
    return found


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def extract_numbers(text: str) -> list[NumberMention]:
    """Numbers the reader would take as data; labels, ordinals and dates are skipped."""
    masked = _mask(_mask(text, _ISO_DATE), _DMY_DATE)
    masked = _mask(masked, _LIST_MARKER)
    for pattern in _MASKS:
        masked = _mask(masked, pattern)
    mentions = []
    for m in _NUMBER.finditer(masked):
        readings, decimals = _parse_body(m["body"])
        mentions.append(
            NumberMention(
                text=text[m.start() : m.end()].strip(),
                readings=readings,
                decimals=decimals,
                percent=bool(m["pct"]),
            )
        )
    return mentions


# --- allowed values -------------------------------------------------------------------


def _flatten(value: object) -> Iterable[float]:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int | float):
        yield float(value)
    elif isinstance(value, str):
        for mention in extract_numbers(value):
            yield from mention.readings[0]
        yield from (float(n) for n in re.findall(r"\d+(?:\.\d+)?", value))
    elif isinstance(value, dict):
        for v in value.values():
            yield from _flatten(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _flatten(v)


NON_BUSINESS_FIELDS = frozenset({"modelo_version"})


def allowed_values(payload: dict, fecha: date | None = None) -> set[float]:
    """Every number the explanation may quote: payload values (nested, and digits inside
    strings such as feature names), the date parts and the number of factors."""
    # Bookkeeping strings (model version ids like "p50:v2") are not business data;
    # their digits would otherwise whitelist 50, 90 and 2 for every proposal.
    business = {k: v for k, v in payload.items() if k not in NON_BUSINESS_FIELDS}
    values = {abs(v) for v in _flatten(business)}
    if fecha is not None:
        values |= {float(fecha.year), float(fecha.month), float(fecha.day)}
    values.add(float(len(payload.get("factores", []))))
    return values


def _matches(value: float, allowed: set[float], decimals: int) -> bool:
    tolerance = 0.5 * 10**-decimals * (1 + 1e-9) + 1e-9
    return any(abs(abs(value) - a) <= tolerance for a in allowed)


def is_supported(mention: NumberMention, allowed: set[float]) -> bool:
    for reading in mention.readings:
        if all(_matches(v, allowed, mention.decimals) for v in reading):
            return True
        if mention.percent and all(
            _matches(v / 100, allowed, mention.decimals + 2) for v in reading
        ):
            return True
    return False


# --- check ----------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardrailResult:
    invalid_numbers: tuple[str, ...] = ()
    invalid_dates: tuple[str, ...] = ()
    expected_risk: RiskLevel = "bajo"
    risk_ok: bool = True
    issues: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues

    def feedback(self) -> str:
        """Retry instructions for the model, naming exactly what was wrong."""
        return " ".join(self.issues)


def _explanation_texts(explicacion: Explicacion) -> list[str]:
    return [explicacion.resumen, *explicacion.factores]


def check_explanation(explicacion: Explicacion, proposal: Proposal) -> GuardrailResult:
    allowed = allowed_values(proposal.llm_payload(), proposal.fecha)
    invalid_numbers: list[str] = []
    invalid_dates: list[str] = []
    for text in _explanation_texts(explicacion):
        invalid_numbers += [m.text for m in extract_numbers(text) if not is_supported(m, allowed)]
        invalid_dates += [raw for raw, d in extract_dates(text) if d != proposal.fecha]
    invalid_numbers = list(dict.fromkeys(invalid_numbers))
    invalid_dates = list(dict.fromkeys(invalid_dates))

    risk = proposal_risk(proposal)
    issues = []
    if invalid_numbers:
        issues.append(
            "Estos números no aparecen en la propuesta: "
            + ", ".join(invalid_numbers)
            + ". Usa solo cifras del JSON, sin hacer cuentas."
        )
    if invalid_dates:
        issues.append(
            f"Estas fechas no coinciden con la propuesta ({proposal.fecha.isoformat()}): "
            + ", ".join(invalid_dates)
            + "."
        )
    if explicacion.nivel_riesgo != risk:
        issues.append(
            f'nivel_riesgo debe ser "{risk}", no "{explicacion.nivel_riesgo}" '
            f"(posicion {_fmt(proposal.posicion)}, P50 {_fmt(proposal.p50)}, "
            f"P90 {_fmt(proposal.p90)})."
        )
    return GuardrailResult(
        invalid_numbers=tuple(invalid_numbers),
        invalid_dates=tuple(invalid_dates),
        expected_risk=risk,
        risk_ok=explicacion.nivel_riesgo == risk,
        issues=tuple(issues),
    )


def _fmt(x: float) -> str:
    return f"{x:g}"
