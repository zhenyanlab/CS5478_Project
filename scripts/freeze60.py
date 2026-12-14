"""Freeze an unused mixed test set for comparing imitation horizons."""
from benchmark53 import generate
from pathlib import Path
import sys
if __name__ == "__main__":
    generate(Path(sys.argv[1])/"fresh60", 60000)
