"""New independent draws. Neither expert is available to the model."""
from pathlib import Path
import sys
import eval111 as e
import wrist114
from predict114 import Catch

def setup(lock,weights):
    e.sim.init(lock)
    e.sim.model=Catch(weights)

def case(job):
    return e.f.case(job,run_model=e.closed_loop,check_expert=e.expert_ok,extra_trial=wrist114.trial)

if __name__=='__main__':
    e.f.main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),worker=case,setup=setup)
