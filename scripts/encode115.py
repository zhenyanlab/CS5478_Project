"""Load this experiment's contact recorder before legacy imports on the remote host."""
import generate115,encode109,sys
from pathlib import Path
if __name__=='__main__':
    encode109.run(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
