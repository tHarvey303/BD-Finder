from .StarFit import StarFit, default_bands, file_urls, FilterArithmeticParser, find_bands, provide_phot
try:  # written by setuptools_scm at build/install time; not tracked in git
    from ._version import __version__
except ImportError:  # running from a source tree that was never built or installed
    __version__ = "unknown"
