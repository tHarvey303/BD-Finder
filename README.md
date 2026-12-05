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

