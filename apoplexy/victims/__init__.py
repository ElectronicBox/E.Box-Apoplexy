"""Victim library: systems Apoplexy can be pointed at."""
from . import battery, cart, grid, pendulum, rtx4090

REGISTRY = {
    "cart": cart.make,
    "pendulum": pendulum.make,
    "grid": grid.make,
    "battery": battery.make,
    "rtx4090": rtx4090.make,
}

__all__ = ["REGISTRY", "cart", "pendulum", "grid", "battery", "rtx4090"]
