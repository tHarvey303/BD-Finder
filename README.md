[![DOI](https://zenodo.org/badge/712418272.svg)](https://doi.org/10.5281/zenodo.18404281)

# BD Fitter


This python package is for fitting brown dwarf (substellar mass object) photometry.  It currently supports the Sonora Bobcat, Cholla, Diamondback and Elf Owl models, and the LOW-Z and ATMO2020 models.
Photometry for a range of filters is provided, and if more are needed the models are automatically downloaded from Zenodo/Harvard DataVerse if not found in directory code is run in.

Model links: 

[Sonora Bobcat](https://zenodo.org/records/5063476) ([Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ac141d))

[Sonora Cholla](https://zenodo.org/records/4450269) ([Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ac3140/meta))

[Sonora Diamondback](https://zenodo.org/records/12735103) ([Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ad71d5/meta))

Sonora Elf Owl ([Y-Type](https://zenodo.org/records/10381250), [T-Type](https://zenodo.org/records/10385821), [L-Type](https://zenodo.org/records/10385987), [Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ad18c2/meta))

[LOWZ](https://doi.org/10.7910/DVN/SJRXUO) ([Paper](https://iopscience.iop.org/article/10.3847/1538-4357/ac013c))

[ATMO2020](https://perso.ens-lyon.fr/isabelle.baraffe/ATMO2020/) ([Paper](https://www.aanda.org/articles/aa/full_html/2020/05/aa37381-19/aa37381-19.html))

An optional PHOENIX synthetic stellar (not sub-stellar) library is also supported, for use as a star/contaminant template set rather than for brown dwarf fitting itself. It is not included by default (`StarFit(libraries=['PHOENIX'])` to opt in) since it is a ~9GB download.

[PHOENIX](https://zenodo.org/records/17674612) ([Paper](https://doi.org/10.1051/0004-6361/201219058))

Please cite all fitted model papers and repositories DOIs if you use this code, this would not be possible without the hard work of the authors of these models.

## Changelog

**v0.2.0 (December 2026): synthetic photometry fix; regenerate any photometry made with earlier versions.**
Before this release `_convolve_sed` averaged f_nu with the f_lambda photon-counting weight T(λ)·λ instead of
T(λ)/λ, so every photometry grid built by BDFit (including the grids shipped in `models/`) and every fit or
colour derived from them was biased. The bias depends on the SED slope and the filter width: flat-f_nu SEDs
are unaffected, medium bands moved by less than ~0.05 mag, and broad bands by 0.1-0.5 mag for brown-dwarf
templates (median shifts: Euclid VIS +0.3 to +0.45 mag, HST/HSC/MegaCam optical bands +0.1 to +0.3 mag,
NISP H -0.1 mag, NIRCam F356W and IRAC 3.6 um +0.1 mag; stellar PHOENIX templates mostly < 0.04 mag).
Because the shift differs between bands, colours (e.g. VIS - H by ~0.5 mag) and fitted parameters changed too.
The grids in `models/` were regenerated with the fixed code (same templates, bands and file format).

## Installation

Clone this repository into a folder, and then do pip install . to install. 

An example of use is available in examples/chi2_testing.ipynb. All the user needs to provide is an array of flux and flux uncertainity, and a list of bands (in SVO filter format, or abbreviated will work if HST/NIRcam filters).

Code is still a work in progress. Contact the author at: thomas.harvey-3@manchester.ac.uk for help, improvements, problems, bugs, complaints etc...


## Fitting and the error model

`StarFit.fit_catalog(fnu=..., efnu=..., bands=...)` fits every template of the chosen libraries to every
object by least squares with one free normalisation per template, and stores `star_chi2`, `star_tnorm`
(NOBJ, NSTAR), `star_min_ix`, `star_min_chi2` and `star_min_chinu`. Bands outside a template's
wavelength range get zero weight for that template (`flux_below_template_range_behaviour`).

Normalisations are non-negative: a template whose least-squares normalisation would be negative gets
`tnorm = 0` and the chi2 of a zero model, since a dwarf cannot have negative flux. This changes the
best template only for objects whose best fit had a negative normalisation (typically low S/N sources);
every other object is unchanged. `allow_negative=True` gives the old unconstrained fit.

The error model follows eazy-py. The fitted data are `fnu*zp` and the variance of band i is
`zp_i^2 * (efnu_i^2 + (sys_err*max(fnu_i, 0))^2 + (tef_i*max(fnu_i, 0))^2)`, with these keyword
arguments, all off by default:

| argument | meaning |
|---|---|
| `zp` | multiplicative zero-point per band (EAZY's `ez.zp`), applied to flux and error; the same as pre-multiplying both |
| `sys_err` | fractional systematic error, positive fluxes only (EAZY's `SYS_ERR`) |
| `min_pc_err`, `min_pc_err_mode` | fractional error floor on positive fluxes, applied before the terms above: `'floor'` is max(efnu, pc*fnu) (EazyRunner's default `fit_min_pc_error`), `'quadrature'` adds pc*fnu in quadrature |
| `template_err` | dwarf template error, like EAZY's TEF: a per-band array, a (NSTAR, NBAND) array, or a callable `f(template_index) -> per-band array` (use `get_template_parameters(i)` to key it on spectral type) |
| `require_full_coverage` | a template that does not cover every band with data gets chi2 = NaN instead of being fitted on fewer bands |

Per-band arrays follow the order of `bands`. Since this version `sys_err` applies only to positive
fluxes, as in EAZY; it used to apply to |fnu|, so fits with `sys_err > 0` and negative fluxes change.
With the defaults the outputs are bit-identical to earlier versions.

Further outputs, per object, for the best template: `star_min_m2lnl` (-2 ln L = chi2 + sum ln(2 pi
sigma_i^2) over the bands it used, sigma in nJy; use it to compare fits made with different error
models), `star_min_logdet` (that sum alone), `star_min_nband` (bands in its chi2) and
`star_min_partial` (True where it used fewer bands than the object has data in, because some lie
outside its wavelength range). `subset` selects objects (rows) and returns their results without
storing them on the instance.

**Fitting what EAZY fitted.** `StarFit.fit_like_eazy(ez, band_map)` takes an `eazy.photoz.PhotoZ`
object after `ez.fit_catalog()` and a dict from EAZY filter number to BDFit band name. It fits the
dwarfs to the data EAZY fitted: `fnu*ext_redden*zp`, errors `efnu_orig*ext_redden*zp` with `SYS_ERR`
added once on positive fluxes, the same objects, bands and `ok_data`. eazy-py's own `fit_phoenix_stars`
adds `SYS_ERR` a second time on top of `ez.efnu`. Milky Way extinction: by default (`mw='eazy'`) the
dwarf templates are unreddened and see the data in the system EAZY's chi2 used (the observed catalogue,
or the catalogue re-reddened by `MW_EBV` when `CAT_HAS_EXTCORR` is set); `mw='behind_dust'` reddens the
dwarf templates by the full `MW_EBV` column instead. With `MW_EBV = 0`, as in the Euclid EazyRunner,
which de-reddens the catalogue per object before EAZY, the two are the same.

It returns the `fit_catalog` results and evaluates both best-fit models under both error models, over
the bands of the best dwarf template's chi2: `bd_chi2` and `gal_chi2_bdweights` (EAZY's `fmodel` under
the dwarf weights, the analogue of eazy's `star_gal_chi2`), and `bd_chi2_eazyweights` and
`gal_chi2_eazyweights` (EAZY's weights, including its template error function at each object's
`zbest`; the latter equals `ez.chi2_best`). Each has a matching `*_m2lnl`, so
`bd_m2lnl - gal_m2lnl_eazyweights` compares each model under its own error model.

```python
band_map = {411: 'NISP.Y', 412: 'NISP.J', 413: 'NISP.H', 410: 'VIS.vis', 18: 'IRAC.I1', 19: 'IRAC.I2'}
res = sf.fit_like_eazy(ez, band_map)
dchi2 = res['bd_chi2'] - res['gal_chi2_bdweights']      # same weights for both models
```

**Test.** `pytest tests/test_eazy_compat.py` checks that default fits are bit-identical to a reference
checkout, each fix and option against an independent calculation, and the EAZY adapter against
`EazyRunner.run_bdfit` and `ez.chi2_best` (the last two need the Euclid scripts and data).

