"""Daily collector entry point. Usage: python collect_snapshot.py --underlyings ^SPX SPY"""

import sys

from volplatform.data.cli import main

if __name__ == "__main__":
    sys.exit(main())
