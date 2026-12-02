# Plotting

The Plotting tab makes SAGE26's diagnostic plots from the open model, with
observations, and opens them over the viewer. They are saved in
`sage_library/plots/` and listed in the Library. It works on SAGE26
models, LightSAGE lightcones and DarkSAGE and DustySAGE runs.

## Choosing the galaxies

The tab runs in steps: choose plots, choose galaxies, set the look, make.

- **Galaxies:** the whole box or lightcone, the active region on the
  Regions tab, or the selected galaxy's group.
- **Use the Filters tab:** applies the Filters tab and the
  Environment checkboxes in the Structure tab as well, so a plot shows what
  the viewer shows.
- **Local z** (lightcones): the redshift slice for the Local and Observed
  plots.

Mass functions are per Mpc³, using the volume of the box, sphere, region or
cone. A filter picks a population in the same volume. A group has no
meaningful volume, and neither does a region of a cone, so those plots show
counts instead.

History plots follow the same selection through every snapshot: a sphere
or box stays where it is, and filters are worked out afresh each snapshot.
A group doesn't exist across snapshots, so they are unavailable for a group.

## The plots

- **Local:** one snapshot, or one slice of a cone.
- **History:** by redshift. In a lightcone, galaxies are grouped by the
  snapshot they were drawn from, and a shallow cone's redshift bins are
  fitted to its own range.
- **Observed** (lightcones with photometry): redshift distribution, number
  counts, colour-magnitude and colour-colour diagrams, luminosity functions,
  BPT and dust attenuation.

Plots a model has no fields for are greyed out.

Runs with `DustySAGEMode` and `DarkSAGEMode` add **Dust** and **Disks** sections, which other runs don't show at all. Observations are there to test against: Beeston et al. (2018) on the dust mass function, Rémy-Ruyer et al. (2014) on dust-to-gas, and Lange et al. (2015) on disc sizes. Lange's are half-light radii of whole late-type galaxies, and the model's half-mass radii of discs.

## Options

Median and 1σ or each galaxy, colour by a property, log or linear axes, axis
limits, a dark background. Save as PNG, PDF, JPEG or SVG; a PNG is always
kept, to show. Observations are always markers, in their own legend.

**Grid of the plots** also makes one figure of every plot made, each shown
whole, as near square as it fits and no more than four across, saved as
`grid_<time>` in the chosen formats. PDF and SVG grids hold the plots as
images; each plot's own file keeps its vectors.

Plots use SAGE26's stylesheet. With no LaTeX installed they fall back to
matplotlib's own maths and a Palatino-style font.
