#!/usr/bin/env python3
"""Launcher: python vc.py <doctor|setup|record|say|benchmark|ui>. Runs on any Python 3.8+."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from voicecloner.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
