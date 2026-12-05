"""Heat release rate obtained by FDS compared with the one the input file prescribes.

The prescribed HRR of a burner is HRRPUA times its area, scaled over time by RAMP_Q
or, without it, by TAU_Q: tanh(t / TAU_Q) when positive, (t / |TAU_Q|)^2 up to
|TAU_Q| when negative, TAU_Q = 1 s by default (FDS User Guide, "Time-Dependent
Heat Release Rate"). FDS adjusts the mass flux of a burner to its specified area,
so the two curves should agree when the fuel burns where it is released.

A burner on a VENT switched by a control (CTRL_ID or DEVC_ID) burns only while the
control is on, and FDS starts its ramp when it switches on (``Source/init.f90`` sets
``T_IGN`` at vent activation, ``Source/wall.f90`` evaluates ramps at ``T - T_IGN``);
the switching times come from CHID_devc_ctrl_log.csv.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Literal

from .fires import Fire, burning_surfaces, find_fires
from .geometry import build_domain
from .parser import FDSParseError, NamelistRecord, parse_file
from .results import ResultsError, is_local_file, read_activations, read_fds_csv

DEFAULT_TAU_Q = 1.0  # s, FDS User Guide
# Fraction of the prescribed peak above which the comparison window starts: the
# growth phase, where a small time shift makes a large relative difference, is left
# out.
WINDOW_FRACTION = 0.5
# Own heuristic: the mean HRR of a burner that burns completely stays within a few
# percent of the prescribed one; 10 % leaves room for fluctuations.
TOLERANCE = 0.10
HRR_COLUMN = "HRR"
MAX_SCANNED = 50

Verdict = Literal["as prescribed", "below", "above"]
# State changes of each control or device by ID: (time in s, switched on).
Switches = dict[str, list[tuple[float, bool]]]


@dataclass
class Ramp:
    """Time scaling of one burning surface, on from ``start_s`` until ``end_s``."""

    times: list[float] = field(default_factory=lambda: [])
    fractions: list[float] = field(default_factory=lambda: [])
    tau: float = DEFAULT_TAU_Q
    start_s: float = 0.0
    end_s: float = math.inf

    def fraction(self, time: float) -> float:
        """Fraction of the peak HRR at ``time`` s."""
        if not self.start_s <= time < self.end_s:
            return 0.0
        elapsed = time - self.start_s
        if self.times:
            return _interpolate(self.times, self.fractions, elapsed)
        if self.tau < 0:
            return min(1.0, (elapsed / -self.tau) ** 2)
        return math.tanh(elapsed / self.tau)


@dataclass
class Prescribed:
    """Prescribed HRR of a case: peak HRR and time scaling of each burner."""

    burners: list[tuple[float, Ramp]]

    @property
    def peak_kw(self) -> float:
        """Sum of the burners' peak HRR (they may peak at different times)."""
        return sum(hrr for hrr, _ in self.burners)

    def at(self, time: float) -> float:
        """Prescribed HRR in kW at ``time`` s."""
        return sum(hrr * ramp.fraction(time) for hrr, ramp in self.burners)


class NotComparable(ValueError):
    """The input file does not prescribe an HRR that can be compared."""


def prescribed_hrr(
    records: list[NamelistRecord], switches: Switches | None = None
) -> Prescribed:
    """HRR prescribed by the burners of a case; NotComparable if it cannot be known.

    ``switches`` gives the logged state changes of controls and devices, needed
    when a burner is switched on by one; None when no log was found.
    """
    if any(record.group == "MATL" for record in records):
        raise NotComparable(
            "the case has MATL records: pyrolysis models release fuel that the input "
            "file does not prescribe."
        )
    fires = find_fires(records, build_domain(records))
    burning = [fire for fire in fires if fire.objects]
    if not burning:
        raise NotComparable("no burner (SURF with HRRPUA or MLRPUA) is applied.")
    surfaces = burning_surfaces(records)
    ramps = _ramps(records)
    objects = {(record.group, record.line): record for record in records}
    burners: list[tuple[float, Ramp]] = []
    for fire in burning:
        surface = surfaces[fire.surf_id][0]
        if surface.number("SPREAD_RATE") is not None:
            raise NotComparable(f"SURF {fire.surf_id} spreads (SPREAD_RATE).")
        ramp = _ramp(surface, ramps)
        trigger = _trigger(fire, objects)
        if trigger is not None:
            ramp.start_s, ramp.end_s = _on_interval(trigger, records, switches)
        burners.append((_peak(fire), ramp))
    return Prescribed(burners)


def _trigger(fire: Fire, objects: dict[tuple[str, int], NamelistRecord]) -> str | None:
    """Control or device that switches the burner's vents, None if always on."""
    triggers: set[str | None] = set()
    for key in fire.objects:
        record = objects[key]
        trigger = record.text("CTRL_ID") or record.text("DEVC_ID")
        if trigger is not None and record.group == "OBST":
            raise NotComparable(
                f"OBST at line {record.line} with SURF {fire.surf_id} is created or "
                f"removed by {trigger}: its burning time is not prescribed."
            )
        triggers.add(trigger)
    if len(triggers) > 1:
        raise NotComparable(
            f"the vents of SURF {fire.surf_id} are switched by different controls: "
            "give each its own SURF to compare them."
        )
    return triggers.pop()


def _on_interval(
    trigger: str, records: list[NamelistRecord], switches: Switches | None
) -> tuple[float, float]:
    """First time span in s during which ``trigger`` is on (start inf if never)."""
    if switches is None:
        raise NotComparable(
            f"a burner is switched by {trigger} and the activation times are unknown: "
            "CHID_devc_ctrl_log.csv was not found next to the HRR file."
        )
    initially_on = any(
        record.group in ("CTRL", "DEVC")
        and record.text("ID") == trigger
        and record.params.get("INITIAL_STATE") is True
        for record in records
    )
    start = 0.0 if initially_on else None
    for time, switched_on in sorted(switches.get(trigger, [])):
        if switched_on and start is None:
            start = time
        elif not switched_on and start is not None:
            return start, time
    return (math.inf if start is None else start), math.inf


def _peak(fire: Fire) -> float:
    if fire.hrr is None:
        raise NotComparable(f"the HRR of SURF {fire.surf_id} is unknown.")
    return fire.hrr


def _ramps(records: list[NamelistRecord]) -> dict[str, list[tuple[float, float]]]:
    ramps: dict[str, list[tuple[float, float]]] = {}
    for record in records:
        ramp_id = record.text("ID")
        time, fraction = record.number("T"), record.number("F")
        if (
            record.group == "RAMP"
            and ramp_id
            and time is not None
            and fraction is not None
        ):
            ramps.setdefault(ramp_id, []).append((time, fraction))
    return ramps


def _ramp(surface: NamelistRecord, ramps: dict[str, list[tuple[float, float]]]) -> Ramp:
    ramp_id = surface.text("RAMP_Q")
    if ramp_id is not None:
        points = sorted(ramps.get(ramp_id, []))
        if not points:
            raise NotComparable(f"RAMP_Q {ramp_id} has no &RAMP T, F points.")
        return Ramp([t for t, _ in points], [f for _, f in points])
    return Ramp(tau=surface.number("TAU_Q") or DEFAULT_TAU_Q)


def _interpolate(times: list[float], values: list[float], time: float) -> float:
    if time <= times[0]:
        return values[0]
    for (t0, v0), (t1, v1) in pairwise(zip(times, values, strict=True)):
        if time <= t1:
            return v0 if t1 == t0 else v0 + (v1 - v0) * (time - t0) / (t1 - t0)
    return values[-1]


def compare_hrr(
    prescribed: Prescribed, times: list[float], values: list[float]
) -> dict[str, object]:
    """Mean obtained and prescribed HRR once the prescribed HRR passes half its peak."""
    rows = [
        (time, value, prescribed.at(time))
        for time, value in zip(times, values, strict=True)
        if not math.isnan(value)
    ]
    reached = max((expected for _, _, expected in rows), default=0.0)
    if reached <= 0:
        raise NotComparable("the prescribed HRR is zero over the simulated times.")
    window = [row for row in rows if row[2] >= WINDOW_FRACTION * reached]
    obtained = statistics.fmean(value for _, value, _ in window)
    expected = statistics.fmean(expected for _, _, expected in window)
    ratio = obtained / expected
    start, end = round(window[0][0], 2), round(window[-1][0], 2)
    verdict: Verdict = (
        "below"
        if ratio < 1 - TOLERANCE
        else "above"
        if ratio > 1 + TOLERANCE
        else "as prescribed"
    )
    return {
        "comparable": True,
        "prescribed_peak_kw": round(prescribed.peak_kw, 3),
        "window_s": [start, end],
        "obtained_mean_kw": round(obtained, 3),
        "prescribed_mean_kw": round(expected, 3),
        "ratio": round(ratio, 3),
        "verdict": verdict,
        "message": _message(verdict, ratio, start, end),
    }


def _message(verdict: Verdict, ratio: float, start: float, end: float) -> str:
    share = (
        f"HRR was {ratio:.0%} of the prescribed value between {start:g} and {end:g} s"
    )
    if verdict == "below":
        return (
            f"{share}: part of the fuel does not burn in the domain. Check the "
            "ventilation (under-ventilated fire: oxygen near the fire) and that the "
            "burners are not blocked or partly outside the meshes."
        )
    if verdict == "above":
        return (
            f"{share}: more burns than the burners release. Check for other fuel "
            "sources and the burner areas."
        )
    return f"{share}, within {TOLERANCE:.0%}."


def find_input(folder: Path, chid: str) -> Path | None:
    """The .fds file of ``folder`` whose CHID is ``chid``: CHID.fds first, then others."""
    candidates = [folder / f"{chid}.fds", *sorted(folder.glob("*.fds"))[:MAX_SCANNED]]
    for path in dict.fromkeys(candidates):
        # A link to a file outside the folder is not read (workspace confinement).
        if not is_local_file(path, folder):
            continue
        try:
            records = parse_file(path)
        except FDSParseError:
            continue
        if _chid(records, path) == chid:
            return path
    return None


def _chid(records: list[NamelistRecord], path: Path) -> str:
    for record in records:
        if record.group == "HEAD" and (chid := record.text("CHID")):
            return chid.strip()
    return path.stem


def check_case(input_file: Path | None, hrr_file: Path) -> dict[str, object]:
    """hrr_check entry for a case: the comparison, or why it cannot be made."""
    try:
        if input_file is None:
            raise NotComparable(
                "no .fds file with this CHID in the output folder: the prescribed HRR "
                "is unknown."
            )
        prescribed = prescribed_hrr(parse_file(input_file), _switches(hrr_file))
        table = read_fds_csv(hrr_file)
        if HRR_COLUMN not in table.names:
            raise NotComparable(f"no {HRR_COLUMN} column in {hrr_file.name}.")
        column = table.names.index(HRR_COLUMN)
        return compare_hrr(
            prescribed,
            [row[0] for row in table.rows],
            [row[column] for row in table.rows],
        )
    except (NotComparable, FDSParseError, ResultsError) as error:
        return {"comparable": False, "reason": str(error)}


def _switches(hrr_file: Path) -> Switches | None:
    """State changes logged next to CHID_hrr.csv, by control or device ID."""
    chid = hrr_file.name.removesuffix("_hrr.csv")
    activations = read_activations(hrr_file.parent, chid)
    if activations is None:
        return None
    switches: Switches = {}
    for event in activations:
        time, identifier = event["time_s"], event["id"]
        if isinstance(time, float) and isinstance(identifier, str):
            switches.setdefault(identifier, []).append(
                (time, event["activated"] is True)
            )
    return switches
