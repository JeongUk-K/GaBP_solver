"""Manifold geometry implementations."""

from importlib import import_module

from _my_gbp_cpp import Manifold

from .Euclidean import Euclidean

# Keep the requested filename while exposing a regular class import.
SE2 = import_module('.SE(2)', __name__).SE2
SE3 = Manifold.se3

__all__ = ['Manifold', 'Euclidean', 'SE2', 'SE3']
