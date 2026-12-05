"""Week 5 camera tamper / health monitoring (rules, no model). See docs/WEEK5_TAMPER.md."""
from .config import DEFAULT_CONFIG, TamperConfig, load_config
from .monitor import OWNS_VIEW, PRIORITY, TamperMonitor
from .reference import Reference, ReferenceStore, build_candidate, in_memory_reference
from .stream import RobustCamera, lock_auto
