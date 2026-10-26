"""Independent rear-hitch truck-trailer speed/steering LQR."""

from .core import TrailerLQR, error_dynamics, moving_model, plant_dynamics

__all__ = ["TrailerLQR", "error_dynamics", "moving_model", "plant_dynamics"]
