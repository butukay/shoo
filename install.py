#!/usr/bin/env python3
"""Install this trusted Shoo checkout for the current user."""

from pathlib import Path

import sys

if sys.version_info < (3, 11):
    sys.exit('Shoo requires Python 3.11 or newer.')

sys.dont_write_bytecode = True
source = Path(__file__).resolve().parent
sys.path.insert(0, str(source))

from shoo.distribution import install
from shoo import ShooError

if __name__ == '__main__':
    if len(sys.argv) != 1:
        sys.exit('Run python3 install.py to install or update Shoo for the current user.')
    try:
        install(source)
    except (ShooError, OSError, ValueError) as error:
        sys.exit(f'shoo: {error}')
