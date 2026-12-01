# MIMIC

[MIMIC](https://github.com/darrencroton/mimic) is a framework for building
semi-analytic models. Its physics comes as modules, small pieces such as
cooling, star formation or mergers, which a run file arranges into a
pipeline. A model package is a set of modules with a run file per
simulation. MIMIC ships three that ViSAGE offers:

| Package | What it is |
|---|---|
| **SAGE16** | The published SAGE model (Croton et al. 2016), as MIMIC's modules |
| **SAGE26** | SAGE26 (Bradley et al., in prep.), as MIMIC's modules |
| **Halos only** | Dark-matter haloes, no galaxy physics |
| **HOD** | Galaxies placed in haloes by a halo occupation distribution (Zheng et al. 2007): positions and velocities, no masses |
| **SHAM** | Stellar masses by rank-matching haloes to an observed stellar mass function (Baldry et al. 2012); snapshot by snapshot only |

In Launch Mode, MIMIC has its own card after SAGEswarm. ViSAGE never changes
MIMIC's code: everything it builds or writes goes into folders MIMIC's own
`.gitignore` already ignores.

## Installing

**Clone** downloads MIMIC beside SAGE26. **Install** checks for libyaml and
HDF5 (on a Mac it installs any that are missing with Homebrew), then compiles
MIMIC once as a check. MIMIC compiles a separate program for each package and
simulation; ViSAGE compiles each pair the first time you use it (a few
seconds) and keeps it in `build/visage/` inside the checkout. With MPI on the
machine, MIMIC is built with MPI so runs can use several processes.

MIMIC runs on merger trees already on this machine: SAGE26's (mini-Millennium,
and micro-Uchuu in both its binary and text forms), or trees MIMIC downloaded
itself. Simulations whose trees aren't found are greyed out.

## Building a model

**Run** opens **Build a model**.

![Building a model with variants](../images/mimic_builder.jpg)

- **Start from** picks the package, **Simulation** the trees.
- **Module library** (left): every module the package has. *in use* marks the
  ones in the pipeline; click any to read about it.
- **Pipeline** (middle): the run file's stages, top to bottom: *Before each
  step* and *After each step* run once per FoF group, and each *Each substep*
  phase runs every substep. Each module shows how it runs (*full halo*, *by
  galaxy* or *per event*). Drag a module to reorder it or move it to another
  stage, and use its switch to turn it off.
- **Selected module** (right): what it does, where it runs, **Up**, **Down**,
  **On / off** and **Remove**, and its own parameters to edit, with MIMIC's
  notes on each. Below them are the properties it uses and any modules it
  shares parameters with, and **Physics notes** opens the module's own
  write-up. A module from the library that isn't in the pipeline gets **Add
  to …**, which adds it to the stage of the module last selected.
- **All settings** lists every parameter of the run file, grouped under the
  run file's own headings.

ViSAGE checks the pipeline before it runs (each module is in the package and
can run the way it's set), and MIMIC checks the rest when it starts. Some
modules must sit in a particular order, for example. If MIMIC refuses a
model, the board shows its reason.

What you build is the package's own run file, edited: a module switched off
is commented out, a moved one is a moved line, so MIMIC's comments stay and
the file MIMIC runs is exactly what the page shows. ViSAGE saves it as
`output/visage/<name>.yaml` in the MIMIC checkout.

!!! note "Switches that depend on settings"
    A module can do nothing under some settings. In SAGE26, with
    `CGMrecipeOn 1` (as it ships), cooling and radio-mode AGN heating happen
    inside *Regime aware cooling*, so switching *Radio mode heating* off
    changes nothing; with `CGMrecipeOn 0` it matters. Each module's physics
    notes say when it acts.

## Tree by tree, or snapshot by snapshot

**Walk the trees** chooses how MIMIC runs through the simulation:

- **Tree by tree** (vertical): each merger tree from its earliest progenitors
  to z = 0, one tree file after another.
- **Snapshot by snapshot** (horizontal): the whole box one snapshot at a
  time. MIMIC's horizontal driver reads its own converted form of the trees,
  so the first such run on a simulation converts them with MIMIC's converter
  (`convert/mimic-convert`, about 20 s for mini-Millennium). ViSAGE keeps the
  result in `output/visage/horizontal/<simulation>/` for later runs.

Each choice uses the package's own run file for it, keeping each tab's
physics. ViSAGE uses a package's real-data run file where it has one and
never one that reads MIMIC's test fixtures. Choosing SHAM switches to
snapshot by snapshot, the only way it runs, and keeps SHAM's own output
snapshots: its observed target holds only at low redshift, and MIMIC refuses
any snapshot outside it. MIMIC has validated the horizontal driver as identical, galaxy for
galaxy, to the vertical one for halos-only, SAGE16 and SAGE26 on
mini-Millennium, and for halos-only (and SAGE16 on the text trees) on
micro-Uchuu; its documentation lists the routes it claims. The box opens in
Explore the same way either way.

## Variants

**＋ Variant** adds a tab: a copy of the tab you're on, to change and compare.
Each tab shows how many changes it makes from **Base**, and the name box beside
**This tab** renames it. **Reset** takes a tab back to the package as it
ships; **Delete tab** removes a variant. Changing the simulation keeps every
tab's physics; changing the package starts again from its own run file.

**Run MIMIC** (or **Run all N**) makes every tab as its own box, one after
another, on the same trees. A box is called `<name>_<tab>` (or just `<name>`
with one tab).

## The run page

![Four variants on the board](../images/mimic_board.jpg)

Above the terminal, the board has one row per box: the changes it makes in
words, its status, and at z = 0 the number of galaxies above 10⁹ M☉, the
stellar mass density and the fraction quenched (sSFR below 10⁻¹¹ yr⁻¹, of
galaxies above 10⁹ M☉). The stellar mass functions of the finished boxes are
drawn beside it. **Cancel run** stops the box that's running and the ones
after it.

When it's done, **Open all side by side** opens every box together in
[Multi-box](multi_box.md); **Open one** and Launch Mode's **Load a previous
model** open any of them alone.

![The four boxes side by side](../images/mimic_side_by_side.jpg)

## What the viewer shows

Each run is converted for ViSAGE into `output/visage/<name>/visage/model_0.hdf5`,
apart from MIMIC's own output (whose per-file tables LightSAGE would take for
SAGE rank files), with a `.par` that points the viewer at its trees.
To convert a run made outside ViSAGE:

```bash
python -m visage.io.mimic_hdf5 OUTPUT_DIR --info SIMULATION_INFO_YAML --alist SNAPSHOT_LIST
```

| | SAGE16 | SAGE26 | Halos only |
|---|---|---|---|
| Haloes, galaxies, Structure tab | yes | yes | haloes only |
| Card, colours, filters, plots | the fields it writes | yes | no |
| HD galaxies | discs and bulges | yes | no |
| Find, history, tracking | yes | yes | haloes |
| H₂, CGM, feedback-free bursts, regimes | not in the model | yes | no |
| Photometry | no | no | no |

The converted file holds only what MIMIC wrote, under the names ViSAGE looks
up (`Pos` split into `Posx`, `Posy`, `Posz`; `UniqueGalaxyID` as
`GalaxyIndex`; `MostBoundID` as `SimulationHaloIndex`; `EjectedGas` as
`EjectedMass`). Nothing is derived or filled in: a package that writes no
stellar masses or star formation rates (Halos only, HOD) has none to colour,
filter, plot or show on the card, and those options aren't offered.

Each field keeps MIMIC's own units and description (its `Units` and
`Description` attributes). SAGE16's merger times are cosmic times in Gyr/h,
where SAGE26's are lookback times in Myr; ViSAGE reads each as its units say.
HOD and SHAM keep the halo catalogue in their output as scaffold, with a
ghost flag (`HODGhost`, `ShamGhost`); as MIMIC's documentation says to, the
galaxies are the rows whose flag is 0. HOD's galaxies have no masses, so
none is cut by mass and each shows as a neutral point; SHAM's have stars
and no gas, so their stellar layers show at box scale.
SAGE16 writes one total star formation rate (`StarFormationRate`), not disc
and bulge rates, so ViSAGE uses it as the total and offers no disc or bulge
SFR; HD draws its star-forming light in the disc. MIMIC doesn't record which
galaxy a merging galaxy joins, so tracking stops where a galaxy merges.

Photometry needs each galaxy's full star formation history (SAGE26's
`SaveFullSFH`). MIMIC's SAGE26 package keeps only SAGE26's ten-bin history
within each step, which it doesn't write, and its README lists `SaveFullSFH`
as unsupported, so no MIMIC package writes the history and ViSAGE offers no
photometry for MIMIC boxes. If a future MIMIC writes it, the box gets
photometry as a SAGE26 box does.

## Lightcones

LightSAGE's page lists every MIMIC box beside the SAGE26 models, with its
package. Choose one made to give a lightcone (SAGE26, SAGE16, HOD) and build a
lightcone as from SAGE26. The cone holds the
box's own fields with LightSAGE's sky positions and redshifts, nothing more:

| | Cone holds | In Lightcone view |
|---|---|---|
| SAGE26 | every field, and LightSAGE's `sfr` (disc plus bulge) | as a SAGE26 cone without photometry |
| SAGE16 | its fields; its one `StarFormationRate` is the total | SFR and sSFR from that total |
| HOD | the galaxies, with no masses | neutral points, none cut by mass |

Halos only and SHAM aren't made to give lightcones, and their cards can't be
chosen; each says why. Halos only has haloes and no galaxies. SHAM writes only
the snapshots in its target redshift window (on micro-Uchuu, z = 0 alone), as
MIMIC refuses any other, where a lightcone needs them all from `Snap_0`. A
lightcone run on either stops with the same reason.

None has photometry: no MIMIC package saves star-formation histories, so
choosing a MIMIC box switches photometry off, and the page says why. A box made
before ViSAGE kept its conversion in `visage/` is refused by the lightcone run
(LightSAGE would read MIMIC's own files); run it again, or convert it with the
command above.

## Credits

MIMIC is Darren Croton's ([github.com/darrencroton/mimic](https://github.com/darrencroton/mimic)).
Cite it as its `CITATION.cff` says, and the papers for the package you use:
Croton et al. 2016, ApJS, 222, 22 for SAGE16.
