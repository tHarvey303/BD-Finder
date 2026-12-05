"""Bug fixes in the least-squares core, the EAZY-style error model of fit_catalog, and the
StarFit.fit_like_eazy adapter.

Like the other tests, StarFit() needs network access for the SVO filter list. The regression test
against the main checkout and the EAZY adapter tests need the Euclid scripts and data on /raid and
are skipped where those are missing.
"""
import os
import subprocess
import sys

import astropy.units as u
import numpy as np
import pytest

from BDFit import StarFit

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, '..', 'src'))
LIB_PATH = os.path.abspath(os.path.join(HERE, '..', 'models'))
PY = sys.executable

REFERENCE_SRC = os.environ.get('BDFIT_REFERENCE_SRC', '/nvme/scratch/work/tharvey/brown_dwarfs/src')
REFERENCE_MODELS = os.environ.get('BDFIT_REFERENCE_MODELS', '/nvme/scratch/work/tharvey/brown_dwarfs/models')
FITINPUT = '/raid/scratch/data/euclid/scripts/bd_v3/parent_fits/v3_central/CDFS/tierA_REL/fitinput.fits'
EUCLID_SCRIPTS = '/raid/scratch/data/euclid/scripts'

BANDS = ['VIS.vis', 'NISP.Y', 'NISP.J', 'NISP.H', 'IRAC.I1', 'IRAC.I2', 'HSC.z']


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------

def synthetic(sf, library, bands, nobj=40, seed=1, snr=10.0, frac_neg=0.1):
    """Noisy fluxes (nJy) drawn from random templates of one library, with some negative fluxes."""
    rng = np.random.default_rng(seed)
    grid = sf.template_grids[library]
    idx = [sf.template_bands[library].index(b) for b in bands]
    js = rng.integers(0, grid.shape[1], nobj)
    true = grid[idx][:, js].T / sf.scaling_factors[library] * 1e-19  # O(10-1000) nJy
    true *= 100.0 / np.nanmedian(true, axis=1, keepdims=True)
    err = np.abs(true).mean(axis=1, keepdims=True) / snr * np.ones_like(true)
    flux = true + rng.normal(size=true.shape) * err
    neg = rng.random(flux.shape) < frac_neg
    flux[neg] = -np.abs(flux[neg])
    flux[0, 2] = np.nan  # one missing band
    return flux, err


def reference_chi2(sf, fnu, efnu, zp=None, sys_err=0.0, tef=None, allow_negative=False):
    """Independent chi2 / tnorm for the last fit_catalog call (inputs in the caller's band order)."""
    cols = sf.fit_input_columns
    f = np.asarray(fnu, float)[:, cols]
    e = np.asarray(efnu, float)[:, cols]
    zp = np.ones(f.shape[1]) if zp is None else np.asarray(zp, float)[cols]
    grid = np.asarray(sf.reduced_template_grid, float)        # (NSTAR, NFILT)
    mask = sf.total_filter_mask.astype(float)                  # (NSTAR, NFILT)
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    fpos = np.where(ok, np.maximum(f, 0), 0)
    var = (np.where(ok, e, 1) ** 2 + (sys_err * fpos) ** 2) * zp ** 2
    if tef is None:
        tef_t = np.zeros_like(grid)
    else:
        tef = np.asarray(tef, float)
        tef_t = np.broadcast_to(tef[..., cols], grid.shape)
    d = np.where(ok, f * zp, 0)
    # (NOBJ, NSTAR, NFILT) weights
    v = var[:, None, :] + (tef_t[None] * fpos[:, None, :] * zp) ** 2
    w = ok[:, None, :] * mask[None] / v
    num = (w * d[:, None, :] * grid[None]).sum(-1)
    den = (w * grid[None] ** 2).sum(-1)
    a = num / den
    if not allow_negative:
        a = np.where(a < 0, 0.0, a)  # NaN stays NaN
    chi2 = (w * (d[:, None, :] - a[..., None] * grid[None]) ** 2).sum(-1)
    return chi2, a, w


@pytest.fixture(scope='module')
def sf():
    return StarFit(libraries=['sonora_bobcat', 'ATMO2020'], library_path=LIB_PATH)


@pytest.fixture(scope='module')
def data(sf):
    flux, err = synthetic(sf, 'sonora_bobcat', BANDS)
    return flux, err


# --------------------------------------------------------------------------------------------
# default behaviour is unchanged (regression against the main checkout)
# --------------------------------------------------------------------------------------------

@pytest.mark.skipif(not (os.path.exists(FITINPUT) and os.path.isdir(REFERENCE_SRC)),
                    reason='needs the bd_v3 fit input and the main BDFit checkout')
def test_unconstrained_bit_identical_to_reference(tmp_path):
    """fit_catalog(allow_negative=True) gives bit-identical outputs to the reference checkout's defaults
    (unconstrained normalisations, before 2026-12-02) on 5,000 rows of the bd_v3 CDFS tier-A fit input
    with EazyRunner.run_bdfit's libraries."""
    runner = os.path.join(HERE, '_fit_runner.py')
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    outs, procs = {}, []
    for tag, src in (('ref', REFERENCE_SRC), ('new', SRC)):
        outs[tag] = str(tmp_path / f'{tag}.npz')
        procs.append(subprocess.Popen([PY, '-I', runner, src, REFERENCE_MODELS, FITINPUT, '5000', outs[tag]],
                                      env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
    for p in procs:
        out, _ = p.communicate(timeout=1800)
        assert p.returncode == 0, out.decode()[-3000:]
    a, b = np.load(outs['ref']), np.load(outs['new'])
    assert a['star_chi2'].shape == (5000, a['star_chi2'].shape[1]) and a['star_chi2'].shape[1] > 10000
    for key in ('star_chi2', 'star_tnorm', 'star_min_ix', 'star_min_chi2', 'star_min_chinu', 'best_name',
                'bands_to_fit'):
        x, y = a[key], b[key]
        if x.dtype.kind == 'f':
            assert np.array_equal(x, y, equal_nan=True), key
        else:
            assert np.array_equal(x, y), key


# --------------------------------------------------------------------------------------------
# bug fixes
# --------------------------------------------------------------------------------------------

def test_core_matches_independent_reference(sf, data):
    flux, err = data
    sf.fit_catalog(fnu=flux * u.nJy, efnu=err * u.nJy, bands=list(BANDS), sys_err=0.05)
    chi2, a, _ = reference_chi2(sf, flux, err, sys_err=0.05)
    np.testing.assert_allclose(sf.star_chi2, chi2, rtol=2e-5, atol=1e-4)
    np.testing.assert_allclose(sf.star_tnorm, a, rtol=2e-5)


def test_nonnegative_normalisation_default(sf, data):
    """By default tnorm >= 0; templates whose unconstrained fit is negative get tnorm 0 and the chi2 of
    a zero model; the others are unchanged."""
    flux, err = data
    flux = flux.copy()
    flux[1:4] = -np.abs(flux[1:4])  # objects whose unconstrained fits are negative for most templates
    sf.fit_catalog(fnu=flux * u.nJy, efnu=err * u.nJy, bands=list(BANDS), allow_negative=True)
    a_free = np.array(sf.star_tnorm, float)
    chi2_free = np.array(sf.star_chi2, float)
    assert (a_free < 0).any()
    sf.fit_catalog(fnu=flux * u.nJy, efnu=err * u.nJy, bands=list(BANDS))
    a, chi2 = np.array(sf.star_tnorm, float), np.array(sf.star_chi2, float)
    assert np.nanmin(a) >= 0
    pos = a_free >= 0
    np.testing.assert_array_equal(a[pos], a_free[pos])
    np.testing.assert_array_equal(chi2[pos], chi2_free[pos])
    ref_chi2, ref_a, w = reference_chi2(sf, flux, err)
    np.testing.assert_allclose(chi2, ref_chi2, rtol=2e-5, atol=1e-4)
    assert np.all(a[~pos & np.isfinite(a_free)] == 0)
    # a zero model is never better than the best positive fit, so star_min_chi2 can only rise
    assert np.all(sf.star_min_chi2 >= np.nanmin(chi2_free, axis=1) - 1e-3)


def test_subset_equals_full_fit(sf, data):
    """subset (objects) used to fail: the full-size ok_data/zp masks were applied to sliced arrays."""
    flux, err = data
    zp = np.linspace(0.9, 1.1, len(BANDS))
    kw = dict(fnu=flux * u.nJy, efnu=err * u.nJy, bands=list(BANDS), sys_err=0.03, zp=zp)
    full = sf.fit_catalog(**kw)
    full = {k: np.copy(v) for k, v in full.items() if k != 'subset'}
    rows = np.array([0, 3, 4, 10, 17])
    boolean = np.zeros(len(flux), bool)
    boolean[rows] = True
    for subset in (rows, boolean):
        res = sf.fit_catalog(subset=subset, **kw)
        for key in ('star_chi2', 'star_tnorm', 'star_min_ix', 'star_min_chi2', 'star_min_chinu',
                    'star_min_m2lnl', 'star_min_nband', 'star_min_partial'):
            np.testing.assert_array_equal(res[key], full[key][rows], err_msg=key)


def test_sys_err_positive_only(sf, data):
    """sys_err adds sys_err*max(fnu, 0): negative fluxes keep their catalogue error (EAZY convention)."""
    flux, err = data
    neg = -np.abs(flux[:3])
    sf.fit_catalog(fnu=neg * u.nJy, efnu=err[:3] * u.nJy, bands=list(BANDS), sys_err=0.0)
    chi2_0 = sf.star_chi2.copy()
    sf.fit_catalog(fnu=neg * u.nJy, efnu=err[:3] * u.nJy, bands=list(BANDS), sys_err=0.2)
    np.testing.assert_array_equal(sf.star_chi2, chi2_0)
    # and for mixed-sign data the result matches the max(fnu, 0) reference, not |fnu|
    sf.fit_catalog(fnu=flux * u.nJy, efnu=err * u.nJy, bands=list(BANDS), sys_err=0.2)
    chi2, _, _ = reference_chi2(sf, flux, err, sys_err=0.2)
    np.testing.assert_allclose(sf.star_chi2, chi2, rtol=2e-5, atol=1e-4)
    has_neg = (np.nan_to_num(flux) < 0).any(axis=1)
    assert has_neg.sum() > 5


def test_zp_equals_premultiplying(sf, data):
    flux, err = data
    zp = np.array([1.05, 0.97, 1.02, 0.99, 1.10, 0.92, 1.01])
    kw = dict(bands=list(BANDS), sys_err=0.03, min_pc_err=0.05, template_err=np.full(len(BANDS), 0.04))
    a = {k: np.copy(v) for k, v in sf.fit_catalog(fnu=flux * u.nJy, efnu=err * u.nJy, zp=zp, **kw).items()
         if k != 'subset'}
    b = sf.fit_catalog(fnu=flux * zp * u.nJy, efnu=err * zp * u.nJy, **kw)
    # star_chi2 is float32: allow a few float32 ulps (summation order differs between numpy versions)
    np.testing.assert_allclose(a['star_chi2'], b['star_chi2'], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(a['star_tnorm'], b['star_tnorm'], rtol=1e-4)
    np.testing.assert_array_equal(a['star_min_ix'], b['star_min_ix'])
    np.testing.assert_allclose(a['star_min_m2lnl'], b['star_min_m2lnl'], rtol=1e-6)
    # zp = ones is the old behaviour exactly
    c = {k: np.copy(v) for k, v in sf.fit_catalog(fnu=flux * u.nJy, efnu=err * u.nJy, bands=list(BANDS),
                                                  zp=np.ones(len(BANDS))).items() if k != 'subset'}
    d = sf.fit_catalog(fnu=flux * u.nJy, efnu=err * u.nJy, bands=list(BANDS))
    np.testing.assert_array_equal(c['star_chi2'], d['star_chi2'])


def test_legacy_fit_lsq(sf, data):
    """_fit_lsq (sys_err**max(fnu,0) typo) now delegates to _fit_lsq_mask without band masking."""
    flux, err = data
    sf.fit_catalog(fnu=flux * u.nJy, efnu=err * u.nJy, bands=list(BANDS))
    res = sf._fit_lsq(sf.reduced_template_grid, sys_err=0.1)
    grid = np.asarray(sf.reduced_template_grid, float)
    f, e, ok = sf.fnu, sf.efnu, sf.ok_data
    var = np.where(ok, e, 1) ** 2 + (0.1 * np.where(ok, np.maximum(f, 0), 0)) ** 2
    w = ok / var
    d = np.where(ok, f, 0)
    a = (w * d) @ grid.T / (w @ (grid.T ** 2))
    a = np.where(a < 0, 0.0, a)  # non-negative normalisations (default)
    chi2 = ((d[:, None, :] - a[..., None] * grid[None]) ** 2 * w[:, None, :]).sum(-1)
    np.testing.assert_allclose(res['star_chi2'], chi2, rtol=2e-5, atol=1e-4)
    sub = sf._fit_lsq(sf.reduced_template_grid, sys_err=0.1, subset=np.array([1, 2]))
    np.testing.assert_array_equal(sub['star_chi2'], res['star_chi2'][[1, 2]])


def test_unknown_band_keeps_columns_aligned(sf, data):
    """An unrecognised band in the middle of `bands` used to shift every later column by one, and
    was removed from the caller's list."""
    flux, err = data
    ref = {k: np.copy(v) for k, v in sf.fit_catalog(fnu=flux * u.nJy, efnu=err * u.nJy,
                                                    bands=list(BANDS)).items() if k != 'subset'}
    bands = BANDS[:2] + ['NOT_A_BAND'] + BANDS[2:]
    junk = np.full((len(flux), 1), 1e4)
    f2 = np.hstack([flux[:, :2], junk, flux[:, 2:]])
    e2 = np.hstack([err[:, :2], junk, err[:, 2:]])
    zp2 = np.ones(len(bands))
    res = sf.fit_catalog(fnu=f2 * u.nJy, efnu=e2 * u.nJy, bands=bands, zp=zp2)
    assert bands == BANDS[:2] + ['NOT_A_BAND'] + BANDS[2:]
    # equal up to float32 rounding (with numpy 1.26 the extra column changes the reduction order)
    np.testing.assert_allclose(res['star_chi2'], ref['star_chi2'], rtol=1e-6, atol=0)


def test_min_pc_err_definitions(sf, data):
    """'floor' = EazyRunner default (max(err, f*pc) for f > 0, err > 0); 'quadrature' = its
    add_min_flux_error_in_quadrature mode."""
    flux, err = data
    pc = 0.2
    pos = np.isfinite(flux) & (flux > 0) & (err > 0)
    e_floor = err.copy()
    m = pos & (err / np.where(pos, flux, 1) < pc)
    e_floor[m] = flux[m] * pc
    e_quad = err.copy()
    e_quad[pos] = np.sqrt(err[pos] ** 2 + (flux[pos] * pc) ** 2)
    for mode, e_ref in (('floor', e_floor), ('quadrature', e_quad)):
        a = sf.fit_catalog(fnu=flux * u.nJy, efnu=err * u.nJy, bands=list(BANDS), min_pc_err=pc,
                           min_pc_err_mode=mode)['star_chi2'].copy()
        b = sf.fit_catalog(fnu=flux * u.nJy, efnu=e_ref * u.nJy, bands=list(BANDS))['star_chi2']
        np.testing.assert_allclose(a, b, rtol=1e-6, err_msg=mode)


def test_template_err_forms(sf, data):
    flux, err = data
    tef = np.array([0.02, 0.05, 0.05, 0.05, 0.1, 0.1, 0.03])
    kw = dict(fnu=flux * u.nJy, efnu=err * u.nJy, bands=list(BANDS))
    a = sf.fit_catalog(template_err=tef, **kw)['star_chi2'].copy()
    b = sf.fit_catalog(template_err=lambda i: tef, **kw)['star_chi2'].copy()
    np.testing.assert_allclose(a, b, rtol=1e-6)
    chi2, _, _ = reference_chi2(sf, flux, err, tef=tef)
    np.testing.assert_allclose(a, chi2, rtol=2e-5, atol=1e-4)
    # template-dependent: larger error for the second library
    nb = sf.idx_ranges['sonora_bobcat'][1]
    per = np.where(np.arange(sf.reduced_template_grid.shape[0])[:, None] < nb, tef, 3 * tef)
    c = sf.fit_catalog(template_err=lambda i: per[i], **kw)
    chi2, _, w = reference_chi2(sf, flux, err, tef=per)
    np.testing.assert_allclose(c['star_chi2'], chi2, rtol=2e-5, atol=1e-4)
    # -2lnL uses the best template's own variance
    rows = np.arange(len(flux))
    wb = w[rows, c['star_min_ix']]
    logdet = np.where(wb > 0, np.log(2 * np.pi / np.where(wb > 0, wb, 1)), 0).sum(1)
    np.testing.assert_allclose(c['star_min_logdet'], logdet, rtol=1e-7)


# --------------------------------------------------------------------------------------------
# new outputs
# --------------------------------------------------------------------------------------------

def test_m2lnl_hand_example(sf):
    """-2 ln L = chi2 + sum ln(2 pi sigma^2) over the bands used, computed by hand for one object."""
    bands = ['NISP.Y', 'NISP.J', 'NISP.H', 'IRAC.I1']
    sf.fit_catalog(fnu=np.array([[1.0, 2.0, 2.0, 3.0]]) * u.nJy, efnu=np.ones((1, 4)) * u.nJy, bands=bands)
    lib_grid = np.asarray(sf.reduced_template_grid, float)
    j = 5
    t = lib_grid[j]
    fnu = np.array([[3.0 * t[0] + 1, 3.0 * t[1] - 2, 3.0 * t[2] + 0.5, np.nan]])
    # fnu is in fitted-band order already (bands_to_fit is model_filters order: NISP.Y, J, H, IRAC.I1?)
    order = sf.fit_input_columns
    inp = np.empty_like(fnu)
    inp[:, order] = fnu
    efnu = np.empty_like(fnu)
    efnu[:, order] = [[0.5, 1.0, 2.0, 1.0]]
    res = sf.fit_catalog(fnu=inp * u.nJy, efnu=efnu * u.nJy, bands=bands, sys_err=0.1)
    best = res['star_min_ix'][0]
    tb = lib_grid[best]
    f = fnu[0, :3]
    sig2 = np.array([0.5, 1.0, 2.0]) ** 2 + (0.1 * np.maximum(f, 0)) ** 2
    a = np.sum(f * tb[:3] / sig2) / np.sum(tb[:3] ** 2 / sig2)
    chi2 = np.sum((f - a * tb[:3]) ** 2 / sig2)
    m2lnl = chi2 + np.sum(np.log(2 * np.pi * sig2))
    assert res['star_min_nband'][0] == 3
    assert not res['star_min_partial'][0]
    assert res['star_min_chi2'][0] == pytest.approx(chi2, rel=1e-5)
    assert res['star_min_m2lnl'][0] == pytest.approx(m2lnl, rel=1e-6, abs=1e-5)
    assert res['star_min_logdet'][0] == pytest.approx(np.sum(np.log(2 * np.pi * sig2)), rel=1e-10)


def test_coverage_flag_and_require_full_coverage(sf):
    """With flux_below_template_range_behaviour='clip', Sonora Bobcat (from 0.40 um) does not cover
    MegaCam.u, while ATMO2020 (from 0.30 um) does."""
    bands = ['MegaCam.u', 'VIS.vis', 'NISP.Y', 'NISP.J', 'NISP.H']
    assert sf.filter_wavs['MegaCam.u'].to_value(u.um) < 0.40
    libs = ['sonora_bobcat', 'ATMO2020']
    nbob = sf.idx_ranges['sonora_bobcat'][1]
    lib = 'sonora_bobcat'
    idx = [sf.template_bands[lib].index(b) for b in bands]
    j = 600
    f = sf.template_grids[lib][idx, j] / sf.scaling_factors[lib] * 1e-18
    f = f * 100 / f[-1]
    f[0] = 50.0  # flux in u that no Bobcat template is asked to fit
    fnu = np.vstack([f, f]) * u.nJy
    efnu = np.vstack([0.05 * np.abs(f) + 1, 0.05 * np.abs(f) + 1]) * u.nJy
    efnu[1, 0] = np.nan * u.nJy  # second object has no u data
    kw = dict(fnu=fnu, efnu=efnu, bands=bands, libraries_to_fit=libs, flux_below_template_range_behaviour='clip')
    res = sf.fit_catalog(**kw)
    res = {k: np.copy(v) for k, v in res.items() if k != 'subset'}
    assert res['star_min_ix'][0] < nbob  # the Bobcat template wins on the four bands it covers
    assert res['star_min_nband'][0] == 4 and res['star_min_partial'][0]
    assert res['star_min_nband'][1] == 4 and not res['star_min_partial'][1]
    assert np.all(np.isfinite(res['star_chi2'][0, :nbob]))
    full = sf.fit_catalog(require_full_coverage=True, **kw)
    assert np.all(np.isnan(full['star_chi2'][0, :nbob]))         # no Bobcat template covers u
    assert np.all(np.isfinite(full['star_chi2'][0, nbob:]))
    assert full['star_min_ix'][0] >= nbob and full['star_min_nband'][0] == 5 and not full['star_min_partial'][0]
    np.testing.assert_array_equal(full['star_chi2'][1], res['star_chi2'][1])  # object 1 unaffected


# --------------------------------------------------------------------------------------------
# EAZY adapter
# --------------------------------------------------------------------------------------------

EAZY_TRANSLATE = {"NISP_Y": "NISP.Y", "NISP_J": "NISP.J", "NISP_H": "NISP.H", "VIS": "VIS.vis",
                  "CFHT_U": "MegaCam.u", "HSC_G": "HSC.g", "HSC_R": "HSC.r", "HSC_I": "HSC.i",
                  "HSC_Z": "HSC.z", "HSC_Y": "HSC.Y", "IRAC_CH1": "IRAC.I1", "IRAC_CH2": "IRAC.I2"}
RUN_BDFIT_LIBRARIES = ["sonora_bobcat", "sonora_cholla", "ATMO2020", "low-z"]
NROWS_EAZY = 300


def _eazy_runner(**kw):
    """A real EazyRunner (eazy_engine.py, unmodified) on the first rows of the bd_v3 fit input."""
    os.environ.setdefault('EAZY_FILTERS_RES', '/nvme/scratch/work/tharvey/EAZY/filters/FILTER.RES.latest')
    os.environ.setdefault('EAZY_TEMP_ERR_FILE',
                          '/nvme/scratch/work/tharvey/EAZY/templates/uvista_nmf/template_error_10.def')
    if EUCLID_SCRIPTS not in sys.path:
        sys.path.insert(1, EUCLID_SCRIPTS)  # after this checkout's src/ (conftest.py puts it first)
    import eazy_engine as EE
    from astropy.table import Table
    assert sys.modules['BDFit.StarFit'].__file__.startswith(SRC)
    t = Table.read(FITINPUT)[:NROWS_EAZY]
    r = EE.EazyRunner(t, field='CDFS', vis_flux_format='{band}_IE_FLUX_APER_10',
                      vis_flux_err_format='{band}_IE_FLUXERR_APER_10', mw_ebv_correction=False, **kw)
    ez = r.run_eazy(N_PROC=1)
    band_map = {int(f): EAZY_TRANSLATE[r._code_to_band[int(f)]] for f in ez.f_numbers}
    return r, ez, band_map


import importlib.util  # noqa: E402

needs_eazy = pytest.mark.skipif(not (os.path.exists(FITINPUT) and os.path.isdir(EUCLID_SCRIPTS)
                                     and importlib.util.find_spec('eazy') is not None),
                                reason='needs eazy-py, the Euclid scripts and the bd_v3 fit input')


@pytest.fixture(scope='module')
def eazy_plain():
    return _eazy_runner(fit_min_pc_error=0.05)


@pytest.fixture(scope='module')
def eazy_zp_sys():
    zps = {'CFHT_U': 1.04, 'HSC_G': 0.98, 'HSC_R': 1.01, 'HSC_I': 0.99, 'HSC_Z': 1.03, 'VIS': 0.95,
           'NISP_Y': 1.02, 'NISP_J': 0.97, 'NISP_H': 1.0, 'IRAC_CH1': 1.08, 'IRAC_CH2': 0.93}
    return _eazy_runner(fit_min_pc_error=0.0, zeropoints=zps, eazy_params={'SYS_ERR': 0.03})


@pytest.fixture(scope='module')
def eazy_dawn_like():
    zps = {'CFHT_U': 1.04, 'HSC_G': 0.98, 'HSC_R': 1.01, 'HSC_I': 0.99, 'HSC_Z': 1.03, 'VIS': 0.95,
           'NISP_Y': 1.02, 'NISP_J': 0.97, 'NISP_H': 1.0, 'IRAC_CH1': 1.08, 'IRAC_CH2': 0.93}
    return _eazy_runner(fit_min_pc_error=0.0, zeropoints=zps,
                        eazy_params={'SYS_ERR': 0.03, 'TEMP_ERR_A2': 1.0,
                                     'TEMP_ERR_FILE': os.environ.get(
                                         'EAZY_TEMP_ERR_FILE',
                                         '/nvme/scratch/work/tharvey/EAZY/templates/uvista_nmf/template_error_10.def')})


@pytest.fixture(scope='module')
def sf_eazy():
    return StarFit(libraries=RUN_BDFIT_LIBRARIES)


@needs_eazy
def test_adapter_plain_equals_fit_catalog(eazy_plain, sf_eazy):
    """(a) SYS_ERR 0, zp 1, no TEF, MW_EBV 0: fit_like_eazy is fit_catalog on ez's fluxes and errors."""
    r, ez, band_map = eazy_plain
    res = sf_eazy.fit_like_eazy(ez, band_map)
    res = {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in res.items()}
    to_njy = res['to_njy']
    f = np.where(ez.ok_data, ez.fnu, np.nan) * to_njy
    e = np.where(ez.ok_data, ez.efnu_orig, np.nan) * to_njy
    bands = [band_map[int(x)] for x in ez.f_numbers]
    ref = sf_eazy.fit_catalog(fnu=f * u.nJy, efnu=e * u.nJy, bands=bands)
    np.testing.assert_array_equal(res['star_min_ix'], ref['star_min_ix'])
    np.testing.assert_allclose(res['star_chi2'], ref['star_chi2'], rtol=1e-6, atol=1e-6)
    # and the same as EazyRunner.run_bdfit (which fits the float64 catalogue, eazy holds float32)
    r.run_bdfit()
    np.testing.assert_allclose(res['star_min_chi2'], r.starfit.star_min_chi2, rtol=1e-4, atol=1e-4)
    assert np.mean(res['star_min_ix'] == r.starfit.star_min_ix) > 0.99
    # with no SYS_ERR/TEF the dwarf and EAZY weights are the same
    np.testing.assert_allclose(res['bd_chi2_eazyweights'], res['bd_chi2'], rtol=1e-5)
    np.testing.assert_allclose(res['gal_chi2_bdweights'], res['gal_chi2_eazyweights'], rtol=1e-5)
    # bd_chi2 (recomputed in the EAZY system) agrees with the fit's own chi2
    np.testing.assert_allclose(res['bd_chi2'], res['star_min_chi2'], rtol=1e-5, atol=1e-5)


@needs_eazy
def test_adapter_zp_sys_equals_run_bdfit_mirroring(eazy_zp_sys, sf_eazy):
    """(b) zp != 1 and SYS_ERR 0.03: fit_like_eazy equals EazyRunner.run_bdfit's hand mirroring
    (flux and error x zp, SYS_ERR x max(f, 0) in quadrature)."""
    r, ez, band_map = eazy_zp_sys
    assert float(ez.param['SYS_ERR']) == 0.03 and np.ptp(ez.zp) > 0.1
    res = sf_eazy.fit_like_eazy(ez, band_map)
    res = {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in res.items()}
    # run_bdfit's mirroring, on eazy's own float32 arrays
    to_njy = res['to_njy']
    zp = np.asarray(ez.zp, float)
    fv = np.where(ez.ok_data, ez.fnu, np.nan) * zp * to_njy
    ev = np.where(ez.ok_data, ez.efnu_orig, np.nan) * zp * to_njy
    ev = np.where(ev > 0, np.sqrt(ev ** 2 + (0.03 * np.maximum(fv, 0)) ** 2), ev)
    bands = [band_map[int(x)] for x in ez.f_numbers]
    ref = sf_eazy.fit_catalog(fnu=fv * u.nJy, efnu=ev * u.nJy, bands=bands)
    np.testing.assert_allclose(res['star_chi2'], ref['star_chi2'], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(res['star_min_ix'], ref['star_min_ix'])
    # the real run_bdfit (float64 catalogue)
    r.run_bdfit()
    np.testing.assert_allclose(res['star_min_chi2'], r.starfit.star_min_chi2, rtol=1e-4, atol=1e-4)
    assert np.mean(res['star_min_ix'] == r.starfit.star_min_ix) > 0.99


@needs_eazy
def test_adapter_galaxy_chi2_matches_eazy(eazy_plain, sf_eazy):
    """(c) no TEF, SYS_ERR 0: gal_chi2_bdweights is EAZY's chi2_best (the refit at zbest = z_ml),
    up to float32 storage, where the dwarf template covers all bands."""
    r, ez, band_map = eazy_plain
    res = sf_eazy.fit_like_eazy(ez, band_map)
    ok = res['gal_ok'] & ~res['partial'] & np.isfinite(res['ez_chi2_best'])
    assert ok.sum() > 0.9 * NROWS_EAZY
    np.testing.assert_allclose(res['gal_chi2_bdweights'][ok], res['ez_chi2_best'][ok], rtol=2e-5, atol=1e-4)
    np.testing.assert_allclose(res['gal_chi2_eazyweights'][ok], res['ez_chi2_best'][ok], rtol=2e-5, atol=1e-4)
    # the catalogue writer carries the comparison only on request
    tab = sf_eazy.make_cat(error_model_columns=True)
    np.testing.assert_array_equal(np.asarray(tab['gal_chi2_bdweights']), res['gal_chi2_bdweights'])
    assert 'm2lnl' in tab.colnames and 'nband' in tab.colnames
    assert 'm2lnl' not in sf_eazy.make_cat().colnames


@needs_eazy
def test_adapter_eazy_weights_include_tef(eazy_dawn_like, sf_eazy):
    """DAWN-like error model (zp, SYS_ERR 0.03, TEF A2 = 1): the EAZY-weight evaluation of EAZY's own
    model reproduces ez.chi2_best, so TEF(zbest), zp and SYS_ERR enter exactly as in eazy."""
    r, ez, band_map = eazy_dawn_like
    assert float(ez.param['TEMP_ERR_A2']) == 1.0
    res = sf_eazy.fit_like_eazy(ez, band_map)
    ok = res['gal_ok'] & ~res['partial'] & np.isfinite(res['ez_chi2_best'])
    assert ok.sum() > 0.9 * NROWS_EAZY
    np.testing.assert_allclose(res['gal_chi2_eazyweights'][ok], res['ez_chi2_best'][ok], rtol=2e-5, atol=1e-4)
    # TEF only adds variance: every model's chi2 is smaller under EAZY weights than under dwarf weights
    assert np.all(res['gal_chi2_eazyweights'][ok] <= res['gal_chi2_bdweights'][ok] * (1 + 1e-6))
    assert np.all(res['bd_chi2_eazyweights'][ok] <= res['bd_chi2'][ok] * (1 + 1e-6))
