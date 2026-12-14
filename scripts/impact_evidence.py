"""Audit a 500 Hz contact trace against 50 Hz grip commands."""
import numpy as np


def separation_ms(a, actions, start, hit, trigger, control):
    if (control['physics_samples'] != 6020 or control['missing_bilateral_samples']
            or control['ground'] or control['lost_bilateral_at_control_sample']):
        raise ValueError('Unstable or incomplete no-ball control')
    if start < 250 or not start <= hit < trigger-10 or not a[hit,4]:
        raise ValueError('Missing impact before recovery')
    if not a[start-250:hit,3].all():
        raise ValueError('Lost bilateral grip before impact')
    grip=actions[start//10-25:trigger//10,6]
    if not np.allclose(grip,1,atol=1e-6,rtol=0):
        raise ValueError('Grip command changed before confirmed separation')
    free=~a[hit:trigger,1:3].any(axis=1)
    if not free[-10:].all() or free[0]:
        raise ValueError('Expected contact at impact followed by 20 ms airborne')
    return int(2*np.flatnonzero(np.convolve(free,np.ones(10),'valid')==10)[0])
