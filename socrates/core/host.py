"""Host and library description recorded alongside measured runtimes.

Reported wall times are only comparable across machines when the hardware and
the numerical libraries that produced them are stated, so every timing report
carries this block. Versions are read from package metadata without importing
the packages.
"""

from __future__ import annotations

import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

REPORTED_PACKAGES = ('numpy', 'catboost', 'torch', 'transformers', 'opencv-python-headless', 'Pillow', 'scipy')


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def host_environment():
    return dict(python=sys.version.split()[0], platform=platform.platform(),
                machine=platform.machine(), processor=platform.processor(),
                cpu_count=os.cpu_count(),
                packages={name: package_version(name) for name in REPORTED_PACKAGES})
