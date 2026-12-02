"""Run StarFit.fit_catalog from a given BDFit source tree and save the outputs (used by
test_eazy_compat.py to compare two code versions in separate processes).

usage: python -I _fit_runner.py SRC_DIR LIBRARY_PATH FITINPUT NROWS OUT.npz
"""
import sys

src, library_path, fitinput, nrows, out = sys.argv[1:6]
sys.path.insert(0, src)

import numpy as np  # noqa: E402
import astropy.units as u  # noqa: E402
from astropy.table import Table  # noqa: E402

import BDFit  # noqa: E402
SF = sys.modules['BDFit.StarFit']  # the module (BDFit.StarFit the attribute is the class)

assert SF.__file__.startswith(src), (SF.__file__, src)

# Same libraries and band translation as EazyRunner.run_bdfit
LIBRARIES = ["sonora_bobcat", "sonora_cholla", "ATMO2020", "low-z"]
COLUMNS = [("CFHT_U", "MegaCam.u"), ("HSC_g", "HSC.g"), ("HSC_r", "HSC.r"), ("HSC_i", "HSC.i"),
           ("HSC_z", "HSC.z"), ("VIS_IE", "VIS.vis"), ("NISP_Y", "NISP.Y"), ("NISP_J", "NISP.J"),
           ("NISP_H", "NISP.H"), ("IRAC_CH1", "IRAC.I1"), ("IRAC_CH2", "IRAC.I2")]


def load(fitinput, nrows):
    t = Table.read(fitinput)[:int(nrows)]
    f, e = [], []
    for col, _ in COLUMNS:
        if col == "VIS_IE":
            f.append(np.asarray(t["VIS_IE_FLUX_APER_10"], float))
            e.append(np.asarray(t["VIS_IE_FLUXERR_APER_10"], float))
        else:
            f.append(np.asarray(t[f"{col}_FLUX"], float))
            e.append(np.asarray(t[f"{col}_FLUXERR"], float))
    return np.array(f).T * u.uJy, np.array(e).T * u.uJy, np.asarray(t["ID"])


if __name__ == "__main__":
    fnu, efnu, ids = load(fitinput, nrows)
    sf = SF.StarFit(libraries=LIBRARIES, library_path=library_path)
    kw = {}
    import inspect  # noqa: E402
    if 'allow_negative' in inspect.signature(sf.fit_catalog).parameters:
        kw['allow_negative'] = True  # compare against the old unconstrained behaviour
    sf.fit_catalog(fnu=fnu, efnu=efnu, bands=[b for _, b in COLUMNS], catalogue_ids=ids, **kw)
    names = np.array(["/".join(sf.get_template_name(int(i))) for i in sf.star_min_ix])
    np.savez(out, star_chi2=sf.star_chi2, star_tnorm=sf.star_tnorm, star_min_ix=sf.star_min_ix,
             star_min_chi2=sf.star_min_chi2, star_min_chinu=sf.star_min_chinu, best_name=names,
             bands_to_fit=np.array(sf.bands_to_fit))
