"""Open Verified Math Dataset factory."""

from importlib.metadata import PackageNotFoundError, version

from .diagrams import (
    render_diagram,
    render_diagram_png,
    render_diagram_svg,
    supported_diagram_task_types,
    supports_diagram,
)
from .models import (
    SCHEMA_VERSION,
    DatasetRecord,
    GeneratedProblem,
    RawProblem,
    VerificationLevel,
    VerificationResult,
)

try:
    __version__ = version("open-verified-math-factory")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "SCHEMA_VERSION",
    "DatasetRecord",
    "GeneratedProblem",
    "RawProblem",
    "VerificationLevel",
    "VerificationResult",
    "__version__",
    "render_diagram",
    "render_diagram_png",
    "render_diagram_svg",
    "supported_diagram_task_types",
    "supports_diagram",
]
