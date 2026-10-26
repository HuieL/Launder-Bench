"""Native clone detectors scored through the query-coverage adapter."""
from .java_tools import TACC, Oreo, StoneDetector
from .msccd import MSCCD
from .sourcerercc import SourcererCC

__all__ = ["SourcererCC", "MSCCD", "StoneDetector", "TACC", "Oreo"]
