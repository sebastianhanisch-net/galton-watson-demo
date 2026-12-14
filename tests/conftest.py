"""Gemeinsame Fixtures: die Mini-Verteilung, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gwa_verteilung import Verteilung  # noqa: E402


@pytest.fixture
def mini():
    """Kinderzahl 0, 1, 2 mit Wahrscheinlichkeit 0,1 / 0,6 / 0,3. Handrechnung: m = 1,2; f(s) = s hat die Lösungen 1/3 und 1; f(0) = 1/10; f(f(0)) = 163/1000."""
    return Verteilung("Handbeispiel", (0.1, 0.6, 0.3), "Eigene", (10.0, 60.0, 30.0, 0.0, 0.0))
