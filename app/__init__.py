"""DBOptima application package.

The source modules live in ``backend/app``. This package adds that directory to
its search path so that ``import app.main`` works from the repository root.
"""

import os as _os

__path__.append(
    _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "backend", "app")
)
