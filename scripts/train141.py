"""Single-policy V141. Use only the two supervised action losses for training and selection."""
import sys
from pathlib import Path
from train140 import train

if __name__=='__main__':
    train(Path(sys.argv[1]),'--pilot' in sys.argv,simple=True)
