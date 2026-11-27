"""T_map — set of active global cycles per PE for one (dataflow, layer call).

Format:
  T_map[r][c] = sorted list[int] of global cycle indices at which PE(r,c)
                performed a useful MAC (operand-valid, non-load, non-clear).

Serialization is compact JSON wrapped in gzip (`.json.gz`). Real production
T_maps (e.g. ResNet block1 conv1 at PE 16x16) have millions of active cycles;
gzip cuts the on-disk size ~4x vs raw compact JSON, while the format stays
both human-inspectable (gunzip → cat | jq) and language-portable. The Phase
1 → Phase 2 fault library (Algorithm 2 output) uses Parquet/HDF5; T_maps
remain small enough that JSON is the right level.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TMap:
    dataflow: str           # "WS" / "IS" / "OS"
    pe_rows: int
    pe_cols: int
    # active[(r, c)] = sorted list of global cycle indices.
    active: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    # Optional metadata: layer description, total global cycles in the run.
    meta: dict = field(default_factory=dict)

    def add(self, r: int, c: int, cycle: int) -> None:
        self.active.setdefault((r, c), []).append(cycle)

    def finalize(self) -> None:
        """Sort + dedup every PE's cycle list. Call once after population."""
        for k in list(self.active.keys()):
            self.active[k] = sorted(set(self.active[k]))

    # ---- aggregate views -----------------------------------------------------

    def count(self, r: int, c: int) -> int:
        return len(self.active.get((r, c), []))

    def total_active(self) -> int:
        return sum(len(v) for v in self.active.values())

    def density(self, total_cycles: int) -> float:
        """Average fraction of cycles active over all PEs."""
        n_pes = self.pe_rows * self.pe_cols
        if total_cycles == 0 or n_pes == 0:
            return 0.0
        return self.total_active() / (n_pes * total_cycles)

    # ---- serialization -------------------------------------------------------

    def to_json(self, path: Path, *, compact: bool = True) -> None:
        """Serialize as compact JSON, transparently gzip-compressed when the
        path ends in ``.gz`` (recommended for committed artifacts — large
        T_maps shrink ~4x with no schema change). Pretty-printed mode is
        available via ``compact=False`` for hand-debugging tiny T_maps."""
        payload = {
            "dataflow": self.dataflow,
            "pe_rows": self.pe_rows,
            "pe_cols": self.pe_cols,
            "meta": self.meta,
            "active": {f"{r},{c}": v for (r, c), v in sorted(self.active.items())},
        }
        text = (
            json.dumps(payload, separators=(",", ":"))
            if compact else json.dumps(payload, indent=2)
        )
        if str(path).endswith(".gz"):
            with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as f:
                f.write(text)
        else:
            path.write_text(text)

    @classmethod
    def from_json(cls, path: Path) -> "TMap":
        if str(path).endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = json.loads(path.read_text())
        active: dict[tuple[int, int], list[int]] = {}
        for k, v in data["active"].items():
            r_s, c_s = k.split(",")
            active[(int(r_s), int(c_s))] = list(v)
        return cls(
            dataflow=data["dataflow"],
            pe_rows=data["pe_rows"],
            pe_cols=data["pe_cols"],
            active=active,
            meta=data.get("meta", {}),
        )
