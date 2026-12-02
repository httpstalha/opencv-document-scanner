"""docscan — automatic document scanning with OpenCV.

Finds the four corners of a photographed document, warps it to a flat
top-down view and enhances it into a clean scan. No API keys, no paid
service, everything runs locally.
"""

from .pipeline import ScanResult, scan_image

__all__ = ["ScanResult", "scan_image"]
__version__ = "0.1.0"
