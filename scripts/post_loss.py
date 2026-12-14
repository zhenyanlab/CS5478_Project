"""Compare post-loss opening commands while preserving every pre-loss action."""
from contextlib import contextmanager
from unittest.mock import patch
from controllers.recovery.action_map import map_action,TAU_OPEN

@contextmanager
def recovery_opening(limit):
    if not TAU_OPEN<=limit<=18:raise ValueError('unsupported simulation setting')
    def mapped(action,*args,**kwargs):
        cmd=map_action(action,*args,**kwargs)
        if cmd['tau']>0:cmd['tau']*=limit/TAU_OPEN
        return cmd
    with patch('envs.step_legal.map_action',mapped):
        yield
