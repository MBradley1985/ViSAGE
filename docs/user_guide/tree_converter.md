# Tree converter

SAGE26 reads a handful of merger-tree formats. The
[tree converter](https://github.com/MBradley1985/sage_tree_converter)
turns trees from other halo finders and tree builders into SAGE's LHaloTree
format, so SAGE26 can run on them. ViSAGE uses that fork of
[sage_tree_converter](https://github.com/darrencroton/sage_tree_converter)
and has its own card after SAGEswarm. It never changes the converter's code:
its runs and settings go to folders the converter's `.gitignore` already
ignores.

There are two routes:

- **A format it knows:** a form, and the converter's direct mode does the rest.
- **Something else:** the converter's AI route, in ViSAGE's terminal. An AI
  assistant works out the new format with you, writes a driver for it, tests
  it and converts. You approve each stage.

## Installing

**Clone** downloads the fork beside SAGE26. **Install** makes the converter
its own Python environment (`~/.visage/converter-venv`, Python 3.13 or newer)
and installs its few packages there. No container is needed. The AI route also
needs one of the AI assistant command-line tools the converter supports
(its README lists them), installed and signed in. Without one, the
**Something else** card is greyed out and says why.

## Converting a format it knows

**Run** opens **Convert merger trees**.

![Setting up a conversion](../images/converter_setup.jpg)

- **Merger trees:** the folder holding them. ViSAGE counts the files, says how
  large they are, and guesses the format from the names and contents (AHF
  `_croco` files, Consistent Trees `tree_*.dat`, Gadget-4 HDF5 trees,
  LHaloTree binaries). The guessed format is chosen for you.
- **Their format:** one card per format the converter knows, read from its
  format database. A card marked *matches the files* is the guess.
- **Write them as:** SAGE HDF5 or SAGE binary (SAGE26's `lhalo_hdf5` or
  `lhalo_binary`), **Split over** one file or several, and **How much**:
  **Every tree**, or **Quick test** (the first 100, to check it works).
- **All settings** adds the simulation's cosmology, box size and particle
  mass. Left blank, the converter takes them from the files where it can.

**Name** is the conversion's name: the trees are written as
`<name>_STC.N.hdf5` in `output/visage/<name>/` inside the checkout, with the
job file beside them. A conversion of the same name replaces the old one.
**Convert** shows its progress and, when done, the files written.

## A format it doesn't know

Choose **Something else** and **Start AI-guided conversion**. ViSAGE:

1. links your trees into the checkout as `input/<name>/` (the converter
   reads its input from there; nothing is copied),
2. sets the converter's Python, and SAGE26's program for its test stage, in the
   converter's `.env`, keeping every other line, your keys included,
3. starts the assistant in the checkout, in the full terminal, asking it to
   convert those trees.

Click in the terminal and type your answers there. The converter's own
workflow has four checked stages: it reads the files and maps their fields to
SAGE's, writes and tests a driver, converts, and checks the result by running
SAGE on it. It stops for your approval at each. **Cancel** stops it.

The fork keeps the assistant inside the checkout: it may write files only
there, and its shell commands run in the assistant's sandbox, which lets them
write only in the checkout and the temporary folder. If the sandbox isn't
available on the machine, the assistant refuses to start.

When the session ends, ViSAGE lists the trees written (`output/<name>_STC.*`
in the checkout) and any new format the converter added to its database. A
new format is in your checkout but not committed. Commit it to the fork to
keep it, and the next time it's a card in the form.

## Running SAGE26 on the trees

After a conversion, **Run SAGE26 on these trees** writes a `.par` of the
conversion's name in SAGE26's `input/`, from SAGE26's `millennium.par` with
the simulation put in:

| Setting | From |
|---|---|
| `TreeName`, `TreeType`, `SimulationDir` | the files written |
| `FirstFile`, `LastFile`, `NumSimulationTreeFiles` | how many files |
| `PartMass` | the trees' own header (SAGE26 checks it against the file) |
| `FileWithSnapList`, `LastSnapShotNr` | a scale-factor list beside the trees, Gadget-4's `TreeTimes`, or read from Consistent Trees files |
| `NumOutputs` | `-1`: every snapshot (the template's list is its own simulation's) |
| `Omega`, `OmegaLambda`, `Hubble_h`, `BoxSize` | what you set in the converter's All settings |

SAGE26's setup then opens on it. Anything the converter couldn't know is
listed at the top, under **From the tree converter: check these**:

- a particle mass the converter estimated (if you know the true value, set it
  in the converter's All settings and convert again: on mini-Millennium the
  estimate came out 19% low),
- cosmology or box size still at `millennium.par`'s values,
- a snapshot list it couldn't find,
- any key `millennium.par` sets twice, which SAGE26 refuses.

The physics and output choices are `millennium.par`'s. Change them as for any
SAGE26 run.

## Credits

The tree converter is Darren Croton's
([github.com/darrencroton/sage_tree_converter](https://github.com/darrencroton/sage_tree_converter));
ViSAGE uses the fork at
[github.com/MBradley1985/sage_tree_converter](https://github.com/MBradley1985/sage_tree_converter).
Cite it as its README says, and the papers for the halo finder and tree
builder your trees came from.
