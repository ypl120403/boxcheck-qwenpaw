"""Legacy repository import path; the installed plugin owns the only kernel."""
import sys
from plugin import yolo_audit as _kernel

sys.modules[__name__] = _kernel
