"""The switch that puts another multiplier in the PE.

Each test names the wrong implementation it must catch.
"""

from __future__ import annotations

import os
from pathlib import Path

from phase1.sa_runner import RTL_DIR, mul_sources


def test_default_is_the_exact_multiplier():
    # Wrong: defaulting to whatever a leftover environment variable says, which
    # would silently build every library with an approximate multiplier.
    os.environ.pop("PE_MUL_SOURCES", None)
    assert mul_sources() == [RTL_DIR / "pe" / "pe_mul_exact.v"]


def test_the_variable_replaces_it(monkeypatch):
    # Wrong: appending instead of replacing, which defines pe_mul twice and the
    # compile either fails or picks one of them by file order.
    monkeypatch.setenv("PE_MUL_SOURCES", os.pathsep.join(["/tmp/a.v", "/tmp/b.v"]))
    assert mul_sources() == [Path("/tmp/a.v"), Path("/tmp/b.v")]
    assert RTL_DIR / "pe" / "pe_mul_exact.v" not in mul_sources()


def test_an_empty_variable_falls_back(monkeypatch):
    # Wrong: treating an empty string as a file list, which compiles nothing and
    # leaves pe_mul undefined.
    for value in ("", "   ", os.pathsep):
        monkeypatch.setenv("PE_MUL_SOURCES", value)
        assert mul_sources() == [RTL_DIR / "pe" / "pe_mul_exact.v"]


def test_the_source_lists_start_with_the_multiplier():
    # Wrong: wiring the switch into sa_runner but leaving a hard-coded path in
    # one of the lists, so that dataflow keeps the exact multiplier.
    from phase1.dataflows.input_stationary import IS_RTL_SOURCES
    from phase1.dataflows.output_stationary import OS_RTL_SOURCES
    from phase1.dataflows.ws import WS_RTL_SOURCES
    from phase1.fault_mapping.empirical import _DATAFLOWS

    for lst in (WS_RTL_SOURCES, IS_RTL_SOURCES, OS_RTL_SOURCES):
        assert lst[0] == RTL_DIR / "pe" / "pe_mul_exact.v"
    for spec in _DATAFLOWS.values():
        assert spec.rtl_sources[0] == RTL_DIR / "pe" / "pe_mul_exact.v"
