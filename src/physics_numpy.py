"""Vectorized literal storage/grid equations, float64 and no solver dependency."""
import numpy as np


def transition(market, soc, action, price, re_power=100.0, demand=0.0):
    soc, action = np.broadcast_arrays(np.asarray(soc, np.float64), np.asarray(action, np.float64))
    cap = 20.0 if market == 'DE' else 10.0
    available = np.asarray(re_power, np.float64) if market == 'DE' else 100.0
    charge_soc = np.minimum(soc + np.minimum(-2.5*action, available)*0.92/cap, 0.8)
    discharge_soc = np.maximum(soc - 2.5*action/cap, 0.2)
    after = np.where(action < 0, charge_soc, np.where(action > 0, discharge_soc, soc))
    flow = np.where(action < 0, (soc-after)*cap/0.92,
                    np.where(action > 0, (soc-after)*0.92*cap, 0.0))
    degr = cap*300000.0*np.abs((1-after)**1.14 - (1-soc)**1.14)/(2*6000)
    if market == 'DE':
        delivered = np.maximum(np.asarray(re_power)+flow, 0.0)
        cash = np.where(delivered < demand, (delivered-demand)*(np.asarray(price)+10.), 0.)
    elif market == 'AB':
        cash = flow*(np.asarray(price)+10.)
    else:
        raise ValueError(market)
    return after, flow, degr, cash, cash-degr


def interpolation_indices(grid, after):
    x = np.clip((after-grid[0])/(grid[1]-grid[0]), 0, len(grid)-1)
    lo = np.floor(x).astype(np.int32)
    hi = np.minimum(lo+1, len(grid)-1)
    return lo, hi, x-lo
