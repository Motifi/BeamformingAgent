"""Recompute the variable-history development tables from registered CSI and saved beams."""
from .rescore import main as rescore
from .tables import generate


if __name__ == '__main__':
    rescore()
    generate()
