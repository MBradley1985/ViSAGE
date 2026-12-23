# Lightcone Photometry

The LightSAGE flow's photometry stage (`python -m visage.sed.photometry`) gives every galaxy in a lightcone the magnitudes an observer would measure. The light itself is SAGE26's: run SAGE26 with `MentariSEDOn` 1 or 2 (Mentari's dust, or Trayford et al. 2020's with Dale et al. 2014 emission) and `MentariOutput 2`, and it writes each galaxy's rest-frame spectrum beside its model files (`model_sed_N.hdf5`), which LightSAGE carries into the cone. ViSAGE observes those spectra. The settings used are recorded in the file's `PhotometryHeader`, and SAGE26's spectral grid and SED header in `MentariHeader`.

## Galaxy light: SAGE26's Mentari

SAGE26 builds each galaxy's light when a run ends, by the method of Mentari (Triani, Croton & Sinha 2020; Triani et al. 2023): Bruzual & Charlot (2003) stellar populations from the galaxy's star-formation and metal histories, Charlot & Fall (2000) dust from its `ColdDust` (Lagos et al. 2019 birth clouds, Trayford et al. 2020 diffuse ISM), and the absorbed light re-emitted as Dale et al. (2014) and Safarzadeh et al. (2016) templates. See SAGE26's `docs/outputs.md`, "SED post-processing". Its columns (`Mag_*`, `MagNoDust_*`, `MagApp_*`, `LIR`, `TauV_ISM`, `TauV_BC`, `EtaISM`, and the spectra) reach the cone with SAGE26's names, types and units.

ViSAGE makes no galaxy light of its own, so nothing falls back. A run with `MentariOutput` 0 or 1 has SAGE26's magnitudes but no spectra: ViSAGE shows its `Mag_*` as the cone's rest-frame magnitudes (and colours from them), but makes no observed magnitudes, spectra, mock images, survey selections or fibre spectra, and the stage stops and says how to get them. A run without `MentariSEDOn` has none of these. A run without `DustySAGEMode` has no dust.

## Observed magnitudes

| Step | How |
|---|---|
| Redshifting | The filter is shifted onto SAGE26's rest-frame spectrum at each galaxy's own observed redshift (K-correction), photon-counting AB magnitudes. SAGE26's `MagApp_*` are at the snapshot's redshift; `mag_obs_*` are at the galaxy's. |
| Distance | *D*<sub>L</sub> = (1 + *z*<sub>obs</sub>) *D*<sub>C</sub>(*z*<sub>cos</sub>), so peculiar velocities count (Davis et al. 2011). |
| Intergalactic absorption | The mean Lyman-series and Lyman-continuum absorption of Madau (1995) on the observed frame. It matters where a band sees the rest-frame UV below 1216 Å, so mostly above *z* ≈ 2. |
| Absolute magnitudes | SAGE26's own `Mag_*` (rest frame, at 10 pc), as LightSAGE carries them: ViSAGE makes none. A band SAGE26 didn't compute is added to SAGE26's band list. |
| Filter curves | Mentari's, as SAGE26 packs them, wherever Mentari has the band, so a band observed at z = 0 is SAGE26's own `Mag_*` (exactly: ViSAGE takes SAGE26's spectra in Mentari's L☉, 3.839 × 10³³ erg/s); FSPS's (Conroy, Gunn & White 2009) for the rest (LSST, Euclid, Roman, JWST F150W), and KiDS's from the SVO. All shipped with ViSAGE. The flux and the filter's normalisation are integrated on the same samples of the spectrum, as Mentari does, so the few points SAGE26's spectra have across a far-infrared band don't bias the magnitudes. |

## Resolved discs, the fibre and the HI line

With `DarkSAGEMode`, `AnnulusLight_<band>` holds each annulus's share of the disc's light in that band: SAGE26's `SpectrumYoung` (stars under 10 Myr) placed by `DiscSFR` and its `SpectrumOld` by `DiscStars`, each through the dust as Mentari dims them (the young behind their birth clouds and the diffuse ISM, the old behind the ISM; Charlot & Fall 2000); without them every band is shared by the stars. Together, `SpectrumYoung` + `SpectrumOld` are the stars alone, which the spectrum view shows beside the light through the dust. `FibreLight` is the share of the stars' light inside a 3 arcsec fibre, and `W50_HI` the width of the HI line at half its peak as inclined: each annulus's HI at its circular speed. `CosInclination` is the angle between the galaxy's spin and the line of sight (for the HI line and the pictures; SAGE26's dust draws its own).

## Emission lines (`--lines`)

[OII] 3727, Hβ, [OIII] 5007, Hα, [NII] 6584 and [SII] 6716+6731: `LineLum_*` (erg/s, through the dust), `LineLumIntr_*` (no dust) and `LineFlux_*` (erg/s/cm², observed).

**HII regions.** Lines from the star-forming nebular models of Gutkin, Charlot & Bruzual (2016): Bruzual & Charlot stellar populations through Cloudy, for a Chabrier IMF and constant star formation over 100 Myr, given per unit SFR. Each galaxy's lines are its current SFR times the grid at:

- the cold gas's metallicity;
- the ionisation parameter of SDSS galaxies with its specific SFR, metallicity and density (Kashino & Inoue 2019, eq. 5), with O/H from the solar 12 + log O/H = 8.69 (Asplund et al. 2009);
- the electron density from their eq. 3 (within the grid's 100–1000 cm⁻³);
- dust-to-metal ratio 0.3 and solar C/O, the models' fiducial values.

The lines pass through the birth cloud and the diffuse ISM. SAGE26's spectra have no nebular emission, so the lines aren't in the magnitudes; they are their own columns (Byler et al. 2017), for each metallicity node at a main-sequence galaxy's ionisation parameter.

**AGN.** ViSAGE models no AGN light: anything AGN in ViSAGE uses what SAGE26 itself outputs (HD's nucleus, from `QuasarModeBHaccretionMass`). Cones made before this have AGN columns (`LAGN`, `EddingtonRatio`, `LogU_AGN`, `LineLumAGN_*`, `agn_mag_obs_*`, `AGNObscured`); they are removed when the photometry is made again.

## Survey noise (`--noise`)

`flux_obs_*` and `fluxerr_obs_*` (µJy, in `visage/sed/noise.py`) are the fluxes a survey would catalogue, beside the noiseless magnitudes, for the bands of surveys with a quoted depth. It can also be run on an existing cone: `python -m visage.sed.noise --input <lightcone.h5>`.

Each band's sky noise is set so that a point source at the survey's limit has its quoted signal-to-noise. A galaxy covers more sky than a point source, so its error is that noise over a matched-filter area, 4π(σ<sub>PSF</sub>² + σ<sub>gal</sub>²), with σ<sub>gal</sub> from its half-light radius, plus a 1 % calibration floor in quadrature (Padmanabhan et al. 2008). Source shot noise isn't included. Noise is Gaussian in flux, so a faint galaxy's flux can be negative. Nothing is removed: a catalogue cut is the flux over its error, at the survey's chosen limit.

Depths are those of the mock-image table below, plus SDSS *u* 22.0, *z* 20.5 (Abazajian et al. 2009); DES *i* 23.8, *Y* 21.7 (10σ; Abbott et al. 2021); Pan-STARRS1 *z* 22.3, *y* 21.4 (Chambers et al. 2016); LSST *u* 26.1, *z* 26.1, *y* 24.9 (Ivezić et al. 2019); and WISE W4 6 mJy (Wright et al. 2010).

## Survey catalogues

`python -m visage.sed.survey --input <cone.h5> --survey sdss_main --output <file.fits>` (`visage/sed/survey.py`) measures each galaxy as a survey does, from its disk (exponential) and bulge (de Vaucouleurs), each circularised and broadened by the seeing in quadrature:

- **Petrosian magnitude:** the radius *r*<sub>P</sub> where the surface brightness in 0.8–1.25 *r*<sub>P</sub> is 0.2 of the mean inside it, and the flux inside 2 *r*<sub>P</sub> (Blanton et al. 2001), about 99 % of an exponential and 80 % of a de Vaucouleurs profile.
- **r50 and μ50:** the radius holding half that flux, and the mean surface brightness inside it.
- **Fibre magnitude:** the flux inside the fibre (3″ for SDSS, 2″ for GAMA's).

Apertures are set in the detection band and used in every band. Selections add the survey's noise and its published cuts: the SDSS Main Galaxy Sample, 14.5 < *r* ≤ 17.77 and μ<sub>50</sub> ≤ 24.5 mag arcsec⁻² (Strauss et al. 2002), and GAMA II, *r* < 19.8 (Baldry et al. 2018). One of each pair closer than 55″ is flagged `fibre_collided`, as SDSS can't place fibres closer. Galaxies have no arms or clumps here, so their Petrosian radii are those of smooth profiles.

## Mock images

Lightcone Mode's **Create mock image** (`visage/sed/mock_image.py`) draws the
sky around a galaxy as a survey would record it. Each galaxy is an exponential
disk (`DiskRadius` as its scale length) plus a de Vaucouleurs bulge (its
projected half-light radius 0.752 × `BulgeRadius`, SAGE26's 3D half-mass
radius, as for a Hernquist profile: Hernquist 1990), at its angular size (radius over the
angular-diameter distance). The disk is flattened by its inclination, with
axis ratio *q* = (cos² *i* + *q*₀² sin² *i*)<sup>½</sup>, *q*₀ = 0.2 (Hubble
1926; Holmberg 1958), and turned to the position angle of its spin on the sky.
Disk and bulge fluxes come from their observed-frame magnitudes (or the total,
shared by bulge-to-total stellar mass, when a cone has no disk/bulge
photometry). The image is blurred by the survey's median seeing on its pixel grid (a Moffat profile with β = 4.765 from the ground, Trujillo et al. 2001, and a Gaussian of the quoted FWHM from space; a real SDSS PSF also has a fainter extended wing beyond about 3″ that this omits), with profile centres integrated finely so a cusp doesn't depend on where it falls in a pixel; at survey depth, sky noise is added so that a point source
at the quoted limit has the quoted signal-to-noise. For SDSS and LSST, whose median sky brightness is given below, the galaxies' own shot noise is added too: the sky's mean over its variance gives the electrons per nanomaggy. Colour images are asinh
composites (Lupton et al. 2004).

| Survey | Bands | Pixel | Seeing (FWHM) | Depth | Source |
|---|---|---|---|---|---|
| SDSS | g, r, i | 0.396″ | 1.32″ | 95 % completeness for point sources: g 22.2, r 22.2, i 21.3 (taken as 5σ) | Gunn et al. 2006; Abazajian et al. 2009 |
| DES DR2 (DECam) | g, r, z | 0.263″ | 1.11″, 0.95″, 0.83″ | 10σ in a 1.95″ aperture: g 24.7, r 24.4, z 23.1 | Abbott et al. 2021 |
| Pan-STARRS1 3π | g, r, i | 0.25″ | 1.31″, 1.19″, 1.11″ | 5σ point source: g 23.3, r 23.2, i 23.1 | Chambers et al. 2016 |
| Rubin LSST, 10 years | g, r, i | 0.2″ | 0.7″ | 5σ point source: g 27.4, r 27.5, i 26.8 | Ivezić et al. 2019 |
| 2MASS | J, H, Ks | 1″ (Atlas) | 2.5″ | 10σ point source: J 15.8, H 15.1, Ks 14.3 Vega (+0.91, +1.39, +1.85 to AB) | Skrutskie et al. 2006; Blanton & Roweis 2007 |
| WISE | W1, W2, W3 | 1.375″ (Atlas) | 6.1″, 6.4″, 6.5″ | 5σ point source: 0.08, 0.11, 1 mJy | Wright et al. 2010 |
| GALEX AIS | FUV, NUV | 1.5″ | 4.2″, 5.3″ | 5σ: FUV 19.9, NUV 20.8 | Morrissey et al. 2007 |
| Euclid VIS | VIS | 0.1″ | 0.13″ | 5σ point source: 26.2 | Mellier et al. 2025; Scaramella et al. 2022 |
| Euclid NISP | Y, J, H | 0.298″ | 0.33″, 0.35″, 0.35″ | 5σ point source: 24.4 | Mellier et al. 2025 |
| Roman HLWAS, medium tier | F106, F129, F158 | 0.11″ | diffraction limit: 0.096″, 0.117″, 0.139″ | 5σ point source: 26.5, 26.4, 26.4 | Roman community survey definition |
| HST CANDELS wide | F606W, F814W, F160W | 0.06″ | diffraction limit 0.054″, 0.073″; 0.18″ | 5σ point source: 28.7, 28.0, 27.3 | Grogin et al. 2011; Koekemoer et al. 2011 |
| VISTA VIKING | Y, J, Ks | 0.34″ | 1″ (the survey's limit) | 5σ: 22.3, 22.1, 21.2 AB (as quoted; sources differ on the magnitude system) | Edge et al. 2013 |
| UKIDSS LAS | Y, J, K | 0.4″ | 1.2″ (the survey's limit) | 5σ point source: 20.79, 20.49, 20.09 AB | Lawrence et al. 2007; Hill et al. 2010 |
| Spitzer SWIRE | 3.6, 4.5, 8.0 µm | 0.6″ | 2.05″, 2.05″, 2.5″ | 5σ: 7.3, 9.7, 32.5 µJy (pre-flight) | Lonsdale et al. 2003 |
| Herschel H-ATLAS SPIRE | 250, 350, 500 µm | 6″ | 17.8″, 24″, 35.2″ | 5 × 1σ with confusion: 37, 47, 51 mJy | Valiante et al. 2016; Maddox et al. 2018 |
| Herschel H-ATLAS PACS | 100, 160 µm | 3″ | 11.4″, 13.7″ | 5 × typical noise: 220, 245 mJy | Valiante et al. 2016; Maddox et al. 2018 |
| JWST CEERS | F115W, F200W, F444W | 0.031″ | 0.040″, 0.066″, 0.145″ | 5σ point source: 29.15, 29.17, 28.58 | Bagley et al. 2023 |

Sky brightness (AB mag arcsec⁻²): SDSS *g* 21.84, *r* 20.84, *i* 20.16 (SDSS DR15 imaging data quality); LSST *g* 22.26, *r* 21.20, *i* 20.48 (Ivezić et al. 2019). The other surveys have sky noise only.

The PNG is the colour composite (north up, east left); the FITS file holds one
extension per band in nanomaggies, with a TAN WCS centred on the chosen
galaxy, or on a random point of the cone's sky with **Random patch of sky**.
The image is saved as PNG (default), JPEG or PDF.

`composite` is the one colour renderer, used for mock images and for real FITS
in comparisons, so differences between them aren't display differences. WISE
shows W1 and W2, as unWISE images do, as W3 is far shallower.

With stars on, SDSS, DES and LSST pixels above the CCD full well bleed along
their column, using the published saturation limit of a single exposure.

Colour weights never depend on the cone, so that a model's colours show as
they are. A fixed old population (10 Gyr, solar, Bruzual & Charlot 2003, z = 0.1) has the display
colour of a red galaxy in SDSS's images in optical and near-infrared surveys,
and is white in Spitzer and WISE, so dust shows as red. GALEX and Herschel show
each band in its own noise units. The stretch comes from the mean noise of the
displayed channels, calibrated on SDSS. Real data shown beside a mock goes
through the same weights and renderer.

2MASS, WISE and Herschel maps are smoothed by the beam, so their noise is correlated
on that scale. In SPIRE, the share of the noise from confusion (Nguyen et al.
2010) is common to the bands, as the same unresolved galaxies cause it. The
drawn faint galaxies aren't removed from it, so faint-source confusion is
counted slightly more than once.

**Galaxies beyond this cone** adds a deeper cone's galaxies; it reaches as far
as that cone does, so build a deeper one to see fainter galaxies.

**Subtract sky brightness** (on) sets the sky to black. Off, the sky stays in
the colour image at about 0.1 of full scale, as SDSS, Legacy Survey and
Pan-STARRS cutout services show it. The FITS bands are sky-subtracted either
way.

**Add stars** (off) adds Milky Way stars, which SAGE26 doesn't model, so they
are never on by default. They are a random draw from one square degree at
*b* = 79°: real 2MASS stars at the bright end, where SDSS saturates, and clean
SDSS DR18 stars down to *r* = 22.5. Their number doesn't change with position.
Other bands use a blackbody at each star's temperature (*g*−*r* to *B*−*V*,
Jester et al. 2005; Teff, Ballesteros 2012), which is rough in the UV.

PSFs are measured wherever one exists: real stars stacked from SDSS and
Pan-STARRS FITS, STDPSF for HST, Euclid's Q1 PSF grids, and STPSF for JWST (from
in-flight wavefronts) and Roman (a model, as it hasn't flown). LSST uses Moffat
seeing through its mirror's diffraction; other ground surveys, DES included, use
Moffat seeing at the published value. A small stack of true DES stars agrees
with DES's published seeing, but it's too noisy to use as a kernel.
Stacks of ordinary stars don't reach the wings and spikes of very bright stars.

Sky noise in images is the per-pixel noise measured in real data where it exists:
the median of 11-18 fields for SDSS, DES and Pan-STARRS, about 30% field to
field, and a smaller number of survey fields for Euclid, GALEX, 2MASS, Spitzer
SEIP, H-ATLAS, HST GOODS-S and JWST CEERS, because
resampling coadds smooths it below what a survey's quoted depth implies. Quoted
depths still set the catalogue flux errors.

Source shot noise uses the sky level where it is published: SDSS, LSST and DES
(Abbott et al. 2018). In space the sky is zodiacal light, taken as V = 22.7
(ACS Instrument Handbook) with a solar spectrum, which is too faint at F444W,
where zodiacal and telescope thermal emission take over.

## Not included (yet)

- AGN light (continuum and lines): not ViSAGE's (see Emission lines).
- Line emission from old (post-AGB) stars, which powers many LINER-like spectra in quiescent galaxies.

## References

- Abazajian K. N. et al. 2009, *ApJS* 182, 543
- Abbott T. M. C. et al. 2021, *ApJS* 255, 20
- Asplund M. et al. 2009, *ARA&A* 47, 481
- Blanton M. R. et al. 2001, *AJ* 121, 2358
- Blanton M. R., Roweis S. 2007, *AJ* 133, 734
- Bohlin R. C., Savage B. D., Drake J. F. 1978, *ApJ* 224, 132
- Baldry I. K. et al. 2018, *MNRAS* 474, 3875
- Byler N. et al. 2017, *ApJ* 840, 44
- Chabrier G. 2003, *PASP* 115, 763
- Chambers K. C. et al. 2016, arXiv:1612.05560
- Charlot S., Fall S. M. 2000, *ApJ* 539, 718
- Conroy C., Gunn J. E., White M. 2009, *ApJ* 699, 486; Conroy C., Gunn J. E. 2010, *ApJ* 712, 833
- Davis T. M. et al. 2011, *ApJ* 741, 67
- Gunn J. E. et al. 2006, *AJ* 131, 2332
- Gutkin J., Charlot S., Bruzual G. 2016, *MNRAS* 462, 1757
- Hirschmann M. et al. 2017, *MNRAS* 472, 2468
- Holmberg E. 1958, *Medd. Lunds Astron. Obs. Ser. II* 136, 1
- Hubble E. P. 1926, *ApJ* 64, 321
- Ivezić Ž. et al. 2019, *ApJ* 873, 111
- Kashino D., Inoue A. K. 2019, *MNRAS* 486, 1053
- Leroy A. K. et al. 2008, *AJ* 136, 2782
- Lupton R. et al. 2004, *PASP* 116, 133
- Madau P. 1995, *ApJ* 441, 18
- Lagos C. d. P. et al. 2019, *MNRAS* 489, 4196
- Morrissey P. et al. 2007, *ApJS* 173, 682
- Padmanabhan N. et al. 2008, *ApJ* 674, 1217
- Shamshiri S. et al. 2015, *MNRAS* 451, 2681
- Skrutskie M. F. et al. 2006, *AJ* 131, 1163
- Strauss M. A. et al. 2002, *AJ* 124, 1810
- Trayford J. W. et al. 2020, *MNRAS* 491, 3937
- Triani D. P., Croton D. J., Sinha M. 2020, *Proc. IAU Symp.* 341, 119
- Triani D. P. et al. 2023, *MNRAS* 519, 2500
- Bruzual G., Charlot S. 2003, *MNRAS* 344, 1000
- Dale D. A. et al. 2014, *ApJ* 784, 83
- Safarzadeh M. et al. 2016, *ApJ* 818, 62
- Trujillo I. et al. 2001, *MNRAS* 328, 977
- Wang J. et al. 2016, *MNRAS* 460, 2143
- Wright E. L. et al. 2010, *AJ* 140, 1868

## HD on a lightcone

HD stays separate from mock images, but its light is SAGE26's. Its young and
old stars take the colours of SAGE26's `SpectrumYoung` and `SpectrumOld` (as
observed at the galaxy's redshift on a lightcone, at rest in a box), and one
overall gain, from a first render seen from the observer, puts the whole
galaxy on its g, r, i (SAGE26's `Mag_` in a box). Dust is the photometry's
`TauV_ISM` with Mentari's attenuation curve (`EtaISM`); on a run with annuli
it is star-weighted by annulus and HD's dust map is scaled to it. Without
SAGE26's dust a galaxy has none. Radii are SAGE26's, bulges take the images'
axis ratios, the nucleus is HD's own (from SAGE26's quasar-mode accretion),
and intracluster light is as bright as SAGE26's `IntraClusterStars` against
the galaxy's own stars. Group members are lit by their stellar mass. Arms,
clusters and dust structure are HD's own. Without SAGE26's SED, HD keeps its
own colours and dust.

## What doesn't come from SAGE26

Everything about a galaxy comes from SAGE26's output: stellar mass and its
history in disk and bulge, metallicity per history bin, cold gas and H2, black
hole accretion, position, velocity, spin and radii. These fill what it doesn't
give, each from the literature or real data:

| Stage | Input | Source |
|---|---|---|
| Stars, dust and its emission | SAGE26's own (MentariSEDOn) | Triani et al. 2020, 2023 (Mentari) |
| Lines | HII regions | Gutkin et al. 2016 |
| Light of a galaxy | Exponential disk; de Vaucouleurs bulge, half-light equal to SAGE26's half-mass radius | Assumption |
| Light of a galaxy | Disk thickness 0.2 | Hubble 1926; Holmberg 1958 |
| Light of a galaxy | Bulge axis ratios | Real SDSS early types |
| Images | Noise, seeing, depths, sky levels, saturation | Real data and survey papers |
| Images | PSFs | Measured: stacked real stars (SDSS, Pan-STARRS), STDPSF (HST), Euclid Q1 grids, STPSF (JWST; a model for Roman). Otherwise Moffat seeing |
| Images | Stars (optional) | Real 2MASS and SDSS stars |
| Images | Display stretch, black point, sky level | Display only: never in the FITS. Calibrated on SDSS, and real 2MASS, WISE and Herschel maps reach the same contrast (0.94-1.12 of it) with no change |
| Selections | Survey cuts | Strauss et al. 2002; Baldry et al. 2018 |
| Groups | Linking lengths, virial mass | Van Kempen et al. 2024, 2025 |

Not modelled: arms, rings, dust lanes and tidal features; Galactic extinction.

## Intracluster stars

`visage.sed.components` runs after the photometry, or on its own with `python -m
visage.sed.components --input cone.h5`, and writes `ics_mag_obs_*`. `mag_obs_*`
stays the galaxy's own light.

**Add intracluster stars** in the Image view draws SAGE26's `IntraClusterStars`
as a projected NFW profile with its `Rvir` and `Concentration`, as the ICL traces
the dark matter (Montes & Trujillo 2019; Alonso Asensio et al. 2020), or with the
Duffy et al. (2008) relation where `Concentration` is 0. SAGE26 gives their mass,
metals and deposit times, so they are one population at SAGE26's metallicity and
the mass-weighted age of the central's own stars, or the deposit's age if older.
That age is an assumption.
