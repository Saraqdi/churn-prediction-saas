"""Garante que `src` seja importável nos testes sem precisar instalar o pacote."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
