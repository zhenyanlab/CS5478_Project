"""Separate impact experiment preset. Legacy reproduction keeps its frozen solver."""
def configure(sim,iterations=20):
    if iterations not in (1,20):
        raise ValueError('supported comparison settings are 1 and 20')
    m=sim.model
    m.opt.noslip_iterations=iterations
    m.opt.noslip_tolerance=1e-6
    for j in sim.ids.finger_jnt:
        m.jnt_solref[j]=[.004,1.]
        m.jnt_margin[j]=.003
    m.dof_damping[sim.ids.finger_dof]+=8.
    return sim
