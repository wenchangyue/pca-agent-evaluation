"""Exact approved-symbol lookup against a caller-pinned, local HGNC TSV.

No download, alias guessing, gene/protein equivalence or species conversion.
The snapshot's origin must be verified by its installer; a file hash alone does
not authenticate HGNC. Unknown symbols remain UNVERIFIED.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import replace
from pathlib import Path

from pca_research_agent.decomposition.models import ResearchSubject


class HGNCApprovedSymbols:
    def __init__(self, path: Path, *, expected_sha256: str) -> None:
        if path.is_symlink() or not path.is_file():
            raise ValueError("HGNC snapshot must be a local regular file")
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != expected_sha256:
            raise ValueError("HGNC snapshot hash mismatch")
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")), delimiter="\t")
        if not {"hgnc_id", "symbol", "status"}.issubset(reader.fieldnames or ()):
            raise ValueError("HGNC snapshot is missing required columns")
        self.symbols: dict[str, str] = {}
        for row in reader:
            if row["status"] != "Approved":
                continue
            symbol, identifier = row["symbol"], row["hgnc_id"]
            if not symbol or not re.fullmatch(r"HGNC:[0-9]+", identifier):
                raise ValueError("Invalid approved HGNC row")
            if symbol in self.symbols:
                raise ValueError("Duplicate approved HGNC symbol")
            self.symbols[symbol] = identifier
        if not self.symbols:
            raise ValueError("HGNC snapshot contains no approved symbols")
        self.sha256 = digest

    def normalize(self, subject: ResearchSubject) -> ResearchSubject:
        # Only an exact input symbol is verified; do not trust an LLM's renamed symbol.
        if subject.subject_type not in {"gene", "gene_or_protein"}:
            return subject
        if subject.input_name not in self.symbols:
            return replace(subject, identity_status="UNVERIFIED")
        return replace(subject, normalized_name=subject.input_name,
                       identity_status="VERIFIED_IN_PINNED_HGNC_SNAPSHOT")
