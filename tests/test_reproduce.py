"""Reproduction checks for the conservation-leverage results.

These tests confirm the paper's central, field-independent claims directly from the
deposited derived-data product `data/conservation_leverage_hardened.csv`, using only
the Python standard library. Run with:

    python tests/test_reproduce.py

or under pytest:

    pytest tests/
"""

import csv
import math
import os

EPS = 1e-6
_SUMMARY = "NET_all_cells"  # final CSV row: the net drift total, not a system

_HERE = os.path.dirname(os.path.abspath(__file__))
_CSV = os.path.join(_HERE, "..", "data", "conservation_leverage_hardened.csv")


def angular_separation(a, b):
    """Smallest absolute separation between two azimuths, in [0, 180] degrees."""
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def _read(path=_CSV):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_rows(path=_CSV):
    """The 12 individual aquifer-system rows (excludes the net-total summary row)."""
    return [r for r in _read(path) if r["system"] != _SUMMARY]


def net_azimuth(path=_CSV):
    """Net drift azimuth (deg E), read from the summary row of the same file."""
    for r in _read(path):
        if r["system"] == _SUMMARY:
            return float(r["dir_E"])
    return 64.0  # documented fallback: Seo et al. (2023) sector


def test_sign_criterion():
    """Delta_k > 0 (curbing the system slows the drift) if and only if the system's
    excitation azimuth lies within 90 deg of the net drift azimuth."""
    rows = load_rows()
    net = net_azimuth()
    violations = []
    for r in rows:
        az = float(r["dir_E"])
        dk = float(r["avertable_delta_mas_r600"])
        within_90 = angular_separation(az, net) < 90.0
        if abs(dk) > EPS and (dk > 0) != within_90:
            violations.append((r["system"], az, dk))
    assert not violations, "sign criterion violated for: %r" % violations


def test_sign_stable_across_radii():
    """Every system keeps the sign of Delta_k across partition radii 500/600/800 km."""
    rows = load_rows()
    unstable = []
    for r in rows:
        vals = [
            float(r["avertable_delta_r500"]),
            float(r["avertable_delta_mas_r600"]),
            float(r["avertable_delta_r800"]),
        ]
        nz_signs = {(1 if v > EPS else -1) for v in vals if abs(v) > EPS}
        if len(nz_signs) > 1:
            unstable.append((r["system"], vals))
    assert not unstable, "sign not stable across radii for: %r" % unstable


def test_south_asian_systems_lead():
    """The two largest avertable contributions are the South Asian systems."""
    rows = load_rows()
    ranked = sorted(rows, key=lambda r: float(r["avertable_delta_mas_r600"]), reverse=True)
    top2 = {ranked[0]["system"], ranked[1]["system"]}
    assert any("Indo-Gangetic" in s for s in top2), "Indo-Gangetic not in top 2: %r" % top2
    assert any("Indus" in s for s in top2), "Indus not in top 2: %r" % top2


if __name__ == "__main__":
    rows = load_rows()
    test_sign_criterion()
    test_sign_stable_across_radii()
    test_south_asian_systems_lead()
    print("OK: all reproduction checks passed on %d aquifer systems." % len(rows))
