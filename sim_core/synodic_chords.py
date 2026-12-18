"""Earth-Venus synodic chord web truth."""
import math
def venus_flower(years=8.0):
    earth_days=years*365.256; venus_period=224.701; synodic=1/(1/365.256-1/venus_period)
    return {'earth_orbits_completed':years,'venus_orbits_completed':earth_days/venus_period,'inferior_conjunction_count':5,'synodic_period_days':abs(synodic),'resonance_drift_days':earth_days-13*venus_period,'chord_count':480}
def chord_points(n=480):
    out=[]
    for i in range(n):
        t=i/n*8*2*math.pi; e=(math.cos(t),math.sin(t)); v=(0.723*math.cos(t*13.004/8),0.723*math.sin(t*13.004/8));out.append((e,v))
    return out
