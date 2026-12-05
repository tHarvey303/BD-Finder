"""fit_catalog must match each flux column to its own band when `bands` is not in the order of
StarFit.model_filters (the template-photometry order mismatch fixed on
copilot/fix-brown-dwarf-template-issue).

Uses the shipped sonora_bobcat grid; StarFit() needs network access for the SVO filter list.
"""
import os

import astropy.units as u
import numpy as np
import pytest

from BDFit import StarFit

LIB_PATH = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models'))

# Deliberately not in model_filters order: long to short wavelength, instruments interleaved.
BAND_SETS = {
    'jwst_hst_euclid': ['F444W', 'NISP.H', 'F150W', 'NISP.Y', 'F277W', 'VIS.vis', 'ACS_WFC.F814W', 'F115W',
                        'NISP.J', 'F356W'],
    'with_irac': ['IRAC.I2', 'F444W', 'NISP.H', 'F150W', 'NISP.Y', 'F277W', 'VIS.vis', 'F115W', 'IRAC.I1',
                  'NISP.J'],
}


@pytest.fixture(scope='module')
def sf():
    return StarFit(libraries=['sonora_bobcat'], library_path=LIB_PATH)


@pytest.fixture(params=sorted(BAND_SETS))
def BANDS(request, sf):
    bands = BAND_SETS[request.param]
    split = [b.split('.')[-1] for b in sf.model_filters]
    missing = [b for b in bands if b not in sf.model_filters and b not in split]
    if missing:
        pytest.skip(f'bands not in this grid: {missing}')
    return bands


def _template_photometry(sf, bands, idx):
    """Photometry of template idx (nJy, arbitrary normalisation) in the order of `bands`."""
    lib = 'sonora_bobcat'
    full = []
    split = [b.split('.')[-1] for b in sf.model_filters]
    for b in bands:
        full.append(b if b in sf.model_filters else sf.model_filters[split.index(b)])
    rows = [sf.template_bands[lib].index(b) for b in full]
    phot = sf.template_grids[lib][rows, idx] / sf.scaling_factors[lib]
    return phot * 100.0 / np.median(phot)


@pytest.mark.parametrize('idx', [5, 200, 600])
def test_shuffled_bands_recover_template(sf, BANDS, idx):
    """Noise-free photometry of one template, given in a shuffled band order, is fitted back to
    that template with chi2 ~ 0."""
    phot = _template_photometry(sf, BANDS, idx)
    fnu = np.atleast_2d(phot) * u.nJy
    efnu = 0.05 * fnu
    sf.fit_catalog(fnu=fnu, efnu=efnu, bands=list(BANDS))
    best = int(sf.star_min_ix[0])
    assert sf.star_chi2[0, idx] < 1e-6 * max(1.0, float(np.nanmax(sf.star_chi2[0])))
    assert best == idx or sf.star_min_chi2[0] < 1e-6
    # bands_to_fit and the reordered fluxes are aligned with the template rows
    lib_rows = [sf.model_filters.index(b) for b in sf.bands_to_fit]
    model = sf.reduced_template_grid[idx] * sf.star_tnorm[0, idx]
    assert np.allclose(model, sf.fnu[0], rtol=1e-6)
    assert lib_rows == sorted(lib_rows)


def test_order_invariance(sf, BANDS):
    """Fitting the same object with two different band orders gives identical chi2 vectors."""
    rng = np.random.default_rng(3)
    phot = _template_photometry(sf, BANDS, 321) * (1 + 0.1 * rng.normal(size=len(BANDS)))
    fnu = np.atleast_2d(phot) * u.nJy
    efnu = 0.1 * np.abs(fnu)
    sf.fit_catalog(fnu=fnu, efnu=efnu, bands=list(BANDS))
    chi2_a = sf.star_chi2.copy()
    perm = rng.permutation(len(BANDS))
    sf.fit_catalog(fnu=fnu[:, perm], efnu=efnu[:, perm], bands=[BANDS[i] for i in perm])
    assert np.allclose(chi2_a, sf.star_chi2, rtol=1e-10, equal_nan=True)
