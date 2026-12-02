"""Empirical ultracool-dwarf libraries (v3 raw): loading, grid identity, self-fits and the distance/SpT path.

Needs the shipped models/empirical_ucd[_sd]_v3_synth_raw/ spectra and grids, and network access for the SVO
filter curves on first use (cached in src/BDFit/filters/ afterwards), like the other tests. The comparison with
the bd_v3 analysis grid is skipped when that file is not on disk.
"""
import importlib
import inspect
import os

import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy.table import Table

from BDFit import StarFit

SFM = importlib.import_module('BDFit.StarFit')  # the module (BDFit.StarFit the attribute is the class)

LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
FIELD, SD = 'empirical_ucd_v3_synth_raw', 'empirical_ucd_sd_v3_synth_raw'
N_TEMPLATES = {FIELD: 151, SD: 42}
# Combined field + subdwarf grid read by path by the Euclid bd_v3 pipeline (field columns first).
BD_V3_GRID = ('/raid/scratch/data/euclid/scripts/bd_v2/templates_v3/'
              'empirical_ucd_v3_synth_raw_photometry_grid.hdf5')
BANDS = ['VIS.vis', 'NISP.Y', 'NISP.J', 'NISP.H', 'IRAC.I1', 'IRAC.I2', 'F115W', 'F150W', 'F277W', 'F444W']
TIE_KEYS = ('locus_dYJ', 'locus_dJH', 'locus_dIH', 'irac_tie_dch1', 'irac_tie_dch2',
            'irac_recal_dch1', 'irac_recal_dch2', 'vis_corr_mag')


@pytest.fixture(scope='module')
def sf():
    return StarFit(libraries=[FIELD, SD], library_path=LIB_PATH)


def _strs(values):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def test_registration():
    assert SFM.EMPIRICAL_LIBRARIES == (FIELD, SD)
    assert SFM.DEFAULT_EMPIRICAL_LIBRARY == FIELD
    assert not hasattr(SFM, 'EMPIRICAL_BAND_TIES')
    for lib in (FIELD, SD):
        assert SFM.file_urls[lib] == ['local']
        assert SFM.model_wavelength_ranges[lib] == (0.3, 5.2)
        assert set(SFM.model_parameters[lib]) == {'spt', 'met'}
    # empirical libraries are opt-in: the default StarFit libraries are the model atmospheres
    default_libs = inspect.signature(StarFit.__init__).parameters['libraries'].default
    assert not any(lib.startswith('empirical') for lib in default_libs)


def test_libraries_load(sf):
    for lib, n in N_TEMPLATES.items():
        grid = sf.template_grids[lib]
        assert grid.shape == (len(sf.template_bands[lib]), n)
        assert len(sf.template_names[lib]) == n
        assert sf.template_r_ref[lib] == pytest.approx(0.1)
        assert sf.model_file_extensions(lib) == '.ecsv'
        params = sf.template_parameters[lib]
        for key in ('temp', 'log_g', 'met', 'co', 'spt', 'spt_str', 'subclass', 'source', 'object_name',
                    'quality', 'abs_mag_Y', 'abs_mag_J', 'abs_mag_H', 'abs_mag_IE',
                    'coverage_min_um', 'coverage_max_um', 'extended_blue', 'extended_red'):
            assert key in params, key
            assert len(params[key]) == n, key
        # parameter ranges: numeric SpT on the 0.5-subtype grid listed in model_parameters
        spt = np.asarray(params['spt'], float)
        assert set(spt) <= set(sf.model_parameter_ranges(lib)['spt'])
        assert set(_strs(params['met'])) == set(sf.model_parameter_ranges(lib)['met'])
    spt_f = np.asarray(sf.template_parameters[FIELD]['spt'], float)
    spt_s = np.asarray(sf.template_parameters[SD]['spt'], float)
    assert (spt_f.min(), spt_f.max()) == (6.0, 31.0)       # M6 .. Y1
    assert (spt_s.min(), spt_s.max()) == (6.0, 28.0)       # M6 .. T8
    assert set(_strs(sf.template_parameters[FIELD]['subclass'])) == {'field'}
    sub = _strs(sf.template_parameters[SD]['subclass'])
    assert {c: sub.count(c) for c in set(sub)} == {'sd': 17, 'd/sd': 13, 'esd': 11, 'usd': 1}
    # the combined grid holds both libraries back to back
    assert sf.idx_ranges[FIELD] == (0, 151) and sf.idx_ranges[SD] == (151, 193)


def test_param_files_and_provenance():
    """The .param reader (Table.read(..., names=['path'])) consumes the first line, so the empirical
    .param files carry a 'path' header: every template must survive the read, in provenance order."""
    for lib, n in N_TEMPLATES.items():
        param = Table.read(os.path.join(LIB_PATH, f'{lib}.param'), format='ascii', delimiter=' ', names=['path'])
        assert len(param) == n
        prov = Table.read(os.path.join(LIB_PATH, lib, f'{lib}_provenance.ecsv'), format='ascii.ecsv')
        assert len(prov) == n
        assert set(prov['library']) == {lib}
        names = [str(p).split('/')[-1] for p in param['path']]
        assert names == [f'{nm}_resample.dat' for nm in prov['name']]
        for nm in prov['name']:
            assert os.path.isfile(os.path.join(LIB_PATH, lib, 'spectra', f'{nm}.ecsv')), nm
        with h5py.File(os.path.join(LIB_PATH, f'{lib}_photometry_grid.hdf5'), 'r') as f:
            assert _strs(f['names'][:]) == names


def test_grid_matches_bd_v3(sf):
    """The shipped grids hold the templates, order, meta and bands of the grid the bd_v3 pipeline uses
    (combined grid: field then subdwarfs). The photometry is not compared: that grid was built with the
    pre-0.2.0 T*lambda weight, and the shipped grids were rebuilt with the photon-counting T/lambda
    weight (test_rebuild_from_spectra checks them against the shipped spectra)."""
    if not os.path.isfile(BD_V3_GRID):
        pytest.skip(f'{BD_V3_GRID} not available')
    with h5py.File(BD_V3_GRID, 'r') as f:
        ref = f['template_grid'][:]
        ref_bands = _strs(f.attrs['bands'])
        ref_names = _strs(f['names'][:])
        ref_spt = f['meta']['spt'][:]
        ref_lib = _strs(f['meta']['library'][:])
        assert float(f.attrs['scale']) == float(sf.scaling_factors[FIELD])
        assert float(f.attrs['r_ref_rsun']) == sf.template_r_ref[FIELD]
    cols = {FIELD: slice(0, 151), SD: slice(151, 193)}
    for lib, sl in cols.items():
        assert ref_lib[sl] == [lib] * N_TEMPLATES[lib]
        assert ref_names[sl] == [n.replace('_resample.dat', '') for n in sf.template_names[lib]]
        np.testing.assert_array_equal(ref_spt[sl], np.asarray(sf.template_parameters[lib]['spt'], float))
        shared = [b for b in sf.template_bands[lib] if b in ref_bands]
        assert len(shared) == len(ref_bands) == 55
        rows = [sf.template_bands[lib].index(b) for b in shared]
        rrows = [ref_bands.index(b) for b in shared]
        # same zero pattern (band coverage); values differ by the convolution fix
        np.testing.assert_array_equal(sf.template_grids[lib][rows] > 0, ref[rrows][:, sl] > 0)


def test_no_ties(sf):
    for lib in (FIELD, SD):
        params = sf.template_parameters[lib]
        for key in TIE_KEYS:
            v = np.asarray(params[key], float)
            assert np.all(v == 0.0), key
        for key in ('locus_tied', 'irac_tied'):
            assert not np.any(np.asarray(params[key]).astype(bool)), key


def test_self_fit_every_template(sf):
    """Noiseless photometry of every template at 100 pc is fitted back to that template with chi2 ~ 0,
    at the input distance and spectral type."""
    d_true = 100.0
    r_ref = sf.template_r_ref[FIELD] * u.Rsun
    a = float((r_ref / (d_true * u.pc)).decompose()) ** 2
    idx = [sf.model_filters.index(b) for b in BANDS]
    grid = sf.combined_template_grid[idx, :]
    scale = sf.scaling_factors[FIELD]
    assert scale == sf.scaling_factors[SD]
    flux = (grid / scale * a).T                       # nJy, one row per template
    fnu = flux * u.nJy
    efnu = 0.05 * np.abs(fnu) + 1e-3 * u.nJy
    sf.fit_catalog(fnu=fnu, efnu=efnu, bands=list(BANDS))
    n = grid.shape[1]
    best = np.asarray(sf.star_min_ix, int)
    np.testing.assert_array_equal(best, np.arange(n))
    assert np.max(sf.star_min_chi2) < 1e-6
    # the nearest other template is not degenerate with the input one
    chi2 = np.array(sf.star_chi2, float)
    chi2[np.arange(n), np.arange(n)] = np.inf
    assert np.min(chi2) > 1e-3
    for lib in (FIELD, SD):
        lo, hi = sf.idx_ranges[lib]
        params = sf.template_parameters[lib]
        for j in (lo, (lo + hi) // 2, hi - 1):
            phys = sf.get_physical_params(j, sf.star_tnorm[j, j])
            assert phys['distance'].to_value(u.pc) == pytest.approx(d_true, rel=1e-3)
            assert phys['spt'] == float(params['spt'][j - lo])
            assert phys['spt_str'] == str(params['spt_str'][j - lo])
            assert phys['met'] == str(params['met'][j - lo])
            assert phys['mass'] is None and phys['radius'] is None
            m_h = float(params['abs_mag_H'][j - lo]) + 5 * np.log10(d_true / 10)
            assert phys['app_mag_H'].value == pytest.approx(m_h, abs=1e-3)
    distances, _, _ = sf.get_catalog_physical_params()
    np.testing.assert_allclose(np.asarray(distances, float), d_true, rtol=1e-3)


def test_summary_and_distance(sf):
    """A synthetic L5 field dwarf at 250 pc: distance, SpT and empirical_ucd_summary (default library = v3 field)."""
    params = sf.template_parameters[FIELD]
    j = int(np.argmin(np.abs(np.asarray(params['spt'], float) - 15.0)))
    d_true = 250.0
    a = float((sf.template_r_ref[FIELD] * u.Rsun / (d_true * u.pc)).decompose()) ** 2
    idx = [sf.model_filters.index(b) for b in BANDS]
    flux = sf.template_grids[FIELD][idx, j] / sf.scaling_factors[FIELD] * a
    fnu = np.atleast_2d(flux) * u.nJy
    sf.fit_catalog(fnu=fnu, efnu=0.05 * fnu, bands=list(BANDS))
    best = int(sf.star_min_ix[0])
    assert best == j
    phys = sf.get_physical_params(best, sf.star_tnorm[0, best])
    assert phys['distance'].to_value(u.pc) == pytest.approx(d_true, rel=1e-3)
    assert phys['spt'] == pytest.approx(15.0, abs=0.5)
    summary = sf.empirical_ucd_summary(distance_prior='volume')
    assert summary.meta['library'] == FIELD
    assert summary['best_template'][0] == sf.template_names[FIELD][j]
    assert summary['spt_lo'][0] <= params['spt'][j] <= summary['spt_hi'][0]
    assert summary['best_distance_pc'][0] == pytest.approx(d_true, rel=1e-3)
    assert np.isfinite(summary['chi2_marg'][0])
    # best-fit spectrum (resampled on first use if needed), also in f_lambda
    wav, fl = sf.load_SED(best, 0, wav_unit=u.micron, flux_unit=u.erg / u.s / u.cm**2 / u.AA)
    assert wav.unit == u.micron and fl.unit == u.erg / u.s / u.cm**2 / u.AA
    assert np.nanmax(fl.value) > 0


def test_rebuild_from_spectra(tmp_path):
    """Rebuilding from the shipped spectra through StarFit (resample + build_template_grid, no ties)
    reproduces the shipped grids and .param files. VISTA bands get a looser tolerance: the SVO VISTA
    curves fetched today differ slightly from the cached ones the shipped grids were built with."""
    import shutil
    for lib in (FIELD, SD):
        shutil.copytree(os.path.join(LIB_PATH, lib, 'spectra'), tmp_path / lib / 'spectra')
        shutil.copy(os.path.join(LIB_PATH, lib, f'{lib}_provenance.ecsv'), tmp_path / lib)
    sf2 = StarFit(libraries=[FIELD, SD], library_path=str(tmp_path))
    for lib in (FIELD, SD):
        with open(tmp_path / f'{lib}.param') as a, open(os.path.join(LIB_PATH, f'{lib}.param')) as b:
            assert a.read() == b.read()
        with h5py.File(os.path.join(LIB_PATH, f'{lib}_photometry_grid.hdf5'), 'r') as f:
            ref, ref_bands, ref_names = f['template_grid'][:], _strs(f.attrs['bands']), _strs(f['names'][:])
        assert sf2.template_names[lib] == ref_names
        for band in ref_bands:
            x = sf2.template_grids[lib][sf2.template_bands[lib].index(band)].astype(float)
            y = ref[ref_bands.index(band)].astype(float)
            assert np.array_equal(x > 0, y > 0), band
            ok = y > 0
            if not ok.any():  # band outside every template (zero flux in both)
                continue
            dmag = np.abs(2.5 * np.log10(x[ok] / y[ok])).max()
            assert dmag < (5e-3 if band.startswith('VISTA') else 2e-4), (band, dmag)
