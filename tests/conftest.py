"""Put this checkout's src/ first on sys.path so the tests exercise this tree, not whichever
BDFit happens to be installed in the environment (an editable install of another checkout)."""
import os
import sys

SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
if SRC not in sys.path:
    sys.path.insert(0, SRC)
for _mod in [m for m in sys.modules if m == 'BDFit' or m.startswith('BDFit.')]:
    if not os.path.abspath(getattr(sys.modules[_mod], '__file__', '') or '').startswith(SRC):
        del sys.modules[_mod]
