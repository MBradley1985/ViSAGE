# Changelog

All notable changes to ViSAGE are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Added

- AI assistants can drive ViSAGE (`visage --mcp`, an MCP server; `pip install "sage-viewer[ai]"`). An assistant attaches to a ViSAGE you have open and works in it while you watch, or starts its own, with a browser window or without one (e.g. on an HPC node). It can change everything the viewer shows (Console commands, every panel setting and button, the camera), see the view (screenshots that wait until a change is drawn), read galaxy and halo properties, write stories and render them as movies or stills. It can't open the terminal, update ViSAGE, delete or rename files or close your session; what it makes goes into `sage_outputs/ai/`, never over an existing file. Each ViSAGE answers only this machine and only with its session's token (`~/.config/visage/sessions/`, readable by you alone); `VISAGE_AI=0` turns it off. See the AI Assistants page.
- Stills of a story: `visage --render story.json --render-stills`, or **Render stills** in the Story Mode menu: one PNG of each scene as it stands once staged, with its text.

- Render a story to an MP4 with no one clicking: `visage --par run.par --render story.json` (or a story's title), or **Render movie** in the Story Mode menu while a story is open (saved in `sage_outputs/`; Stop leaves no file). The story plays as Story Mode plays it, but one frame at a time, so the movie is smooth however slowly the machine draws (on an HPC node too). Its titles, headings, citations, equations, images and Story card are drawn in where Story Mode shows them. A fly-through or looping sweep, which runs until Next in a talk, runs for its scene's `dwell_secs`. Options: `--render-out`, `--render-size` (1920x1080), `--render-fps` (30), `--render-quality` (the Record tab's presets, default high). The example tour (4 scenes, 64 s) takes 43 s on an M4 Mac.

### Changed

- HD's star-forming gas is no longer drawn as pink-to-orange HII knots, which tinted whole discs pink: with Gas off a disc shows its young light and clusters only, and with Gas on its ionised gas glows rose (metal-poor) to pink (metal-rich), as HII regions look in true-colour images, at 0.6 of the young light (was 1.5). A nuclear ring keeps its clusters without HII knots.
- HD's radio jets and lobes (Gas on) run orange to pale gold, as radio is drawn in composites such as Centaurus A's, against the blue-purple hot gas; they were patches of blue, purple, red and orange.
- The validation report cuts a box's snapshots side by side (one process each, sized by cores and memory) from 8 written snapshots up, and skips snapshots the run didn't write; below that one process is faster (starting workers costs about a second).
- HD builds a disc's spiral arm field over row slabs in threads: 0.6-1.0 s off each 3-4 s disc map build (the same maps bit for bit).
- Playback recordings encode each snapshot's hold once and link its other frames to it (byte-identical files): a 64-snapshot playback at 1080p spends 1 s on holds instead of 20 s.
- Launch Mode runs SAGE26 (and MIMIC) on several processes by default: the most of the offered counts that the full-speed cores take and that the memory estimate fits (4 on an M-series Mac with 4 performance cores; it was 1 unless you chose). Efficiency cores are left out because a run split evenly waits for its slowest process.
- Launch Mode builds a cone's KD-tree in parts side by side (sage2kdtree --snaps, one process per block of snapshots, as many as the cores, the snapshots and the memory cap allow) and joins them, as the HPC jobs do; it was one process over every snapshot. `python -m visage.io.kdtree_join --plan` gives the parts.

- Launch Mode's new par starts from SAGE26's own `input/millennium_all.par` (every option that SAGE26 has, with its paths set) instead of a copy built into ViSAGE, which lacked SAGE26 1.3's spectra toggles (`MentariSpectra*`), `SaveFullICS`, `MentariICSOn` and `CompressOutputOn`; the copy is kept for a checkout without one. The settings editor shows SAGE26's history, compression and Mentari options together under Outputs & light.

- No stray render window: VTK draws off-screen on every system (it did only on Windows and headless Linux), the same pixels at the same speed; on macOS that was a second window and Dock icon drawing every frame for nobody. `VISAGE_OFFSCREEN=0` brings the window back.
- No more leftover terminal look: headings in sentence case instead of spaced capitals, and the Console history, par editor, card numbers and HPC page in the same font as the rest (digits even-width so columns line up); only real terminal output stays monospace.
- One look everywhere: Space Grotesk on every page (shipped with ViSAGE; it was Roboto in Explore and Space Grotesk in parts of Launch Mode), one cyan (#22d3ee) and one grey palette, and dialogs' buttons in the panels' roles (Export no longer shouts in capitals). The theme is `visage/ui/theme.py`, shared by Explore, Launch Mode and the HPC page; the old DOS Blue CSS (never reached the page) and its Google Fonts request are gone, and stories no longer carry a `theme` (old story files still load).
- The terminal (xterm.js) is served from the package instead of a CDN, so the Console and Launch Mode's terminal work on compute nodes without internet.
- The side panel's code is in four files instead of one: recording and screenshots (`visage/ui/recording.py`), the Console and Library (`console.py`) and HD mode (`hd_panel.py`) beside `navigation_panel.py`, which shrinks from 7,700 lines to 4,600. Nothing changes on screen.
- Tidied: about 400 lines of code nothing called (old camera indicators and jumps, unused panel helpers and readers) and unused imports removed (the linter now catches them); one comoving distance (`visage.sed.cosmology.comoving_mpc`, numpy, within 3e-7 of astropy) and one cosmic-age formula instead of four and two; the KD-tree and cone sizing find a run's files as everything else does (`sage_files.run_files`), so rank files left by an earlier run are never counted. Nine images nothing showed (4.9 MB) are no longer shipped. `joblib` is no longer needed (threads from the standard library); `pyyaml` is declared (MIMIC's parameter files).

### Removed

- HD's lightcone "photometry closure" (bulge share, H-alpha share and intracluster share from disc and bulge magnitudes): no cone has those magnitudes since SAGE26's Mentari light, so it never ran. HD's colours are SAGE26's SpectrumYoung/SpectrumOld with one overall gain to its g, r, i, as before; group members are lit by stellar mass.

### Fixed

- HD kept every view it had shown: its models' VTK objects sat in reference cycles that Python's collector seldom reached, so each view held its textures (~0.5 GB a galaxy on a Mac, where graphics memory counts towards the cap) after HD closed, and the snapshots HD drops to make room were not freed either. Both are freed now. The bench's HD singles, pairs and triplets peak at 3.7 GB on micro-Uchuu (5.1 GB, over the 4 GB cap, before) and 1.5 GB on mini-Millennium (2.5 GB), and HD drags faster (a mini-Millennium galaxy at 47 frames/s, was 14).
- On a Mac the memory cap counts the drawn points' graphics memory: 640 bytes a point there (measured 480-670 on an M4; 64 elsewhere, where it isn't counted). Drawing may take 30% of the cap, ~2 million galaxies and haloes on a 4 GB Mac; a box with more opens with the sample on (as boxes over 4 million already did), and its screenshots and recordings draw the largest sample that fits instead of every point. The bench's synthetic clouds are skipped when they wouldn't fit (its 10-million-point cloud peaked at 4.7 GB of the 4 GB cap). A box refused as too big is told the smallest cap it fits.
- HD no longer pauses the view for a few seconds after a cluster appears: the same galaxy at the next and previous snapshots, built in the background, gathers its members in a thread (micro-Uchuu's richest cluster drags at 42 frames/s straight away; it was under 1 until that finished).
- HD of a cluster gathers its members in a few seconds: their annuli and SAGE26 SED values are read together, not one galaxy at a time (micro-Uchuu's richest cluster, 177 members: 3 s, was 29 s with the app frozen), and the same for the neighbouring cluster built in the background after it. The galaxies read are the same.
- A cone's galaxies with no spectrum from SAGE26 (below its `MentariSpectraMinLogMass`) have no photometry (NaN), not a magnitude of about 701 from zero flux; cones photometered before are read the same way. Those 701s set the median that the false-colour view balances its bands by, so with most galaxies below the limit the view overflowed and lost its colours.
- HD on a cone built without the disc annuli (the HPC jobs' `--exclude 'Disc*'`) draws each galaxy as a run without annuli instead of failing on the first; the radial-profile and rotation buttons appear only where the file has the annuli.
- Par files are read with parameter names in any case, as SAGE26 reads them: `LastSnapshotNr` (SAGE26's own spelling now) was missed and read as 63.
- SAGE26's `<name>_histories_<task>.hdf5` (the history bins Mentari needs but `SaveFull*` leaves out, there while Mentari runs or after it failed) is not taken for a second run.
- A halo-index lock left by a process that ended (killed or crashed) on this machine is taken over at once instead of after 30 minutes.
- The Console's command mode shows the commands you typed again (each history line kept them under the wrong name, so only the answers showed).
- Sizing a KD-tree or planning a cone skips a run in the folder that is missing rank files (crashed or still being written) instead of stopping with an error.
- A lightcone galaxy's card works out its mean stellar age in the run's cosmology (it used Planck 2018's whatever the run).

- On a headless GPU node ViSAGE draws on the GPU (EGL) only when NVIDIA's OpenGL driver is installed; with the compute-only driver (OzSTAR's GPU nodes) it draws on the CPU instead of failing.
- HPC: jobs carry no account or partition (Slurm's defaults); `SBATCH_ACCOUNT` / `SBATCH_PARTITION` choose others, as the docs now say (they said the script asked). The slow account lookup at every start is gone. Prepare jobs' time limits grow with the run (miniUchuu's for miniUchuu, more for bigger). The SSH tunnel command names the login node in full. `sinteractive` gets a proper time for part hours. Log paths and photometry file lists with spaces work. "Install / update tools" no longer fills the home quota with pip's cache and installs `[sed]`; it is terminal-only (not on the HPC page, which runs the code it would update). `./visage-hpc.sh install` remembers its environment. The cone's "Use MPI?" question is gone (it runs as one process: more were slower). The standalone report asks for one core.
- Docs: the memory cap, `--memory-gb`, `--hpc`, `--prepare`, `--index`, `--bench`, `--validate`, `--diagnose`, `--no-browser` and `--side-by-side` described; "half of RAM" and "every snapshot preloaded" corrected.

- Smoother snapshot and colour changes: each point cloud is rebuilt once per change instead of once for the data and again for each mask (and a mask that keeps everything is no change), a hidden layer is rebuilt only when it is shown, and Colour by sets its colormap in the same rebuild. On micro-Uchuu in Chromium a snapshot change takes 0.40 s (0.51 s), with haloes hidden 0.48 s (0.60 s), Colour by sSFR 0.37 s (0.46 s); every frame is identical to before.
- Keyboard flying (WASD / arrows) runs at the mouse's 60 frames a second and moves by the time that passed, so it flies at the same speed on any machine (it was under 30 and slower on a slower machine).
- Frames are JPEG quality 95 everywhere (100 had come back outside Windows): a third of the bytes, visually the same, and quicker over an SSH tunnel.

- The HPC menu prepares a run as two jobs, the second after the first, each sized to its own work (the OzSTAR guide): the halo index and galaxy cache on 4 cores, then the crowding on 8 (94% busy), its memory from the run's biggest snapshot instead of the cache workers'. On a cluster the galaxy cache runs two workers to a core: each mostly waits on Lustre (miniUchuu: 3.3 of 8 cores busy, 55% for the old single job; 594 s with 8 workers, 799 s with 4).

## [2.27.3] — 2026-12-20

### Fixed

- Lightcones from SAGE26 runs with `MentariSEDOn`: LightSAGE could take a run's SED file (`model_sed_0.hdf5`) for its galaxies and stop with "Missing required fields: Posx Posy Posz", depending on the order the folder lists its files. Fixed in LightSAGE `visage-12`, which ViSAGE now needs: update it on the LightSAGE page.
- On Python 3.14, a big box opened with point dilution on no longer raises "There is no current event loop": the sample starts following the camera at the first frame.

## [2.27.2] — 2026-12-19

### Fixed

- On macOS ViSAGE's memory cap counts each process's physical footprint (what Activity Monitor shows), not its resident size, which also counts freed pages the allocator keeps for reuse: an HD build worker showed 1.6 GB resident with 0.15 GB in use. The bench's HD singles, pairs and triplets on millennium peak at 3.0 GB of the 4 GB cap (4.77 GB counted before).
- An HD build splats its star-map levels two at a time and blurs each PSF class as soon as it is whole, so a full-quality build holds ~0.5 GB less (same images, same 2.8 s).

## [2.27.1] — 2026-12-19

### Documentation

- The HPC docs describe how `visage --prepare` builds its galaxy cache (one worker per SAGE26 rank file), where the halo index's scratch goes, how the menu sizes the job, and how long miniUchuu takes; the testing checklist checks the job's report against the OzSTAR guide.

## [2.27.0] — 2026-12-19

### Changed

- The galaxy cache (`visage --prepare` / `--index`) follows SAGE26's MPI layout: a lean copy of each rank file (the columns ViSAGE reads, uncompressed), one worker per rank file reading it front to back in large reads (OzSTAR guide: 4 MB or more), the next read under way while the last one decodes. Reading it a snapshot at a time was tens of thousands of small reads scattered over every rank file (miniUchuu on an OzSTAR CPU node: ~110 MB/s however many processes, 21-23 min; now 10 min on 8 cores). The halo index writes each snapshot once per column instead of in one piece per tree file (832 -> 279 s), its scratch file on node-local disk ($JOBFS) when that has a quarter of the trees free.
- The HPC menu sizes a prepare job from the run (memory for its biggest snapshot's workers, node-local disk for the halo index), and asks for 8 cores for prepare and viewing by default (measured: 16 left half idle).

### Fixed

- Opening a big box after `visage --prepare` counts its biggest snapshot from the galaxy cache, not every rank file (miniUchuu on an OzSTAR CPU node: about 45 s of the start).

---

## [2.26.0] — 2026-12-19

### Changed

- `visage --bench` also times HD while dragging for the most massive single, pair and triplet, with Gas off and on.
- The galaxy cache (`visage --index` / `--prepare`) also holds what drawing a snapshot reads next: its gas, bulge, star formation, motion and the activity markers, 18 columns that were read from every rank file at each snapshot change (27-37 s of miniUchuu's 32 s on Lustre). The cache is about 2.5 times larger (112 bytes a galaxy) and is rebuilt once; the glow crowding already worked out is kept.
- Big boxes (more than 4 M galaxies and haloes in a snapshot) open with level of detail on, before anything is drawn: drawing all of miniUchuu's 20 M galaxies and 24 M haloes took 23 s a frame on an OzSTAR CPU node (software OpenGL) and minutes to the first frame. The budget is 2 M of each on a GPU and 50 k when drawing on the CPU; a click shows everything.
- Draw a sample (big boxes) is now level of detail: every galaxy and halo near the camera is drawn and a thinner sample further away, each kept one enlarged to stand for the ones it replaces, chosen again when the view comes to rest. On a 9.6-million-galaxy box (mini-Millennium tiled to miniUchuu's size) it draws 1.5 M at 34 fps instead of 4-6 fps, matching the full view's brightness within 8% (haloes within 1%).

- **The galaxies' light now comes from SAGE26.** Run SAGE26 with `MentariSEDOn 1` and `MentariOutput 2` (its Mentari post-processing: Triani et al. 2020, 2023) and LightSAGE carries its magnitudes, dust and rest-frame spectra into the cone. ViSAGE's photometry observes those spectra: magnitudes at each galaxy's own redshift through the filters and the intergalactic medium, survey noise, catalogues, mock images, the spectrum view and fibre spectra, as before. FSPS is no longer used or installed, and the `[sed]` extra is astropy alone.
- Viewing a SAGE26 run (a box) shows SAGE26's own magnitudes (`Mag_*` from `model_sed_N.hdf5`) where the run has them.
- Intracluster stars' light uses Bruzual & Charlot (2003) populations, as Mentari does (BC03's 1 Å optical sampling kept as 5 Å bins, flux conserved: within 0.003 mag).
- Filter curves are Mentari's (as SAGE26 packs them) wherever Mentari has the band, FSPS's for the rest, and SAGE26's spectra are read in Mentari's L☉, so ViSAGE's rest-frame magnitudes are SAGE26's own `Mag_*`.
- Galaxy colours (g − r, u − r, ...) are SAGE26's own, from its `Mag_*`: in boxes too, the colour-magnitude and colour-colour plots, the galaxy card's M_r, rest-frame g − r and A_V, and two new Colour-by options, g − r and u − r (rest frame).
- Rest-frame magnitudes are SAGE26's own `Mag_*` alone: the photometry stage makes observed-frame magnitudes only (`--frame` and the wizard's `SED_FRAME` are gone), and removes the `mag_rest_*` copies older cones had. A lightcone shows SAGE26's `Mag_*` (and colours) without ViSAGE's photometry. Without SAGE26's spectra ViSAGE makes no observed magnitudes, spectra, mock images or spectroscopy, and says why; nothing falls back.
- Resolved discs place SAGE26's `SpectrumYoung` and `SpectrumOld` (no dust) through Mentari's dust; together they are the dust-free spectrum in the spectrum view.
- Mock images' colour balance uses a Bruzual & Charlot (2003) old population.
- HD takes its colours and dust from SAGE26 alone: the galaxy's colour is matched to SAGE26's g, r, i (observed on a lightcone, `Mag_*` in a box), its young and older stars' colours are SAGE26's `SpectrumYoung` and `SpectrumOld`, its dust is SAGE26's `TauV_ISM` and `EtaISM` (none when SAGE26 ran without dust). Without SAGE26's SED, HD keeps its own look: its own colours and its own dust estimate.
- A box galaxy's spectrum, as SAGE26 wrote it (rest frame, at 10 pc, its `Mag_*` on it), from the Photometry tab of a run with SAGE26's SED files.
- Released cones keep SAGE26's SED columns with SAGE26's types and units; the spectra go into each piece's `_histories.h5`, and `MentariHeader` holds the spectral grid.
- The wizard's lightcone script and the HPC photometry job drop the synthesis options (metallicity, dust model, dust emission, disk/bulge) and pass SAGE26's output folder; the wizard's SAGE26 parameters gain `MentariSEDOn` and `MentariOutput`.
- ViSAGE tells SAGE26's SED files (`model_sed_N.hdf5`) from its rank files everywhere it looks for them.

### Removed

- ViSAGE's own SED synthesis (FSPS stellar populations, its dust and infrared re-emission, the disk and bulge magnitudes) and the GPU photometry option.
- ViSAGE's own AGN light: the quasar continuum (`agn_mag_obs_*`, `AGNObscured`), the AGN narrow-line emission (`LineLumAGN_*`, and its share of `LineLum_*`), and `LAGN`, `EddingtonRatio` and `LogU_AGN`. AGN emission is left to SAGE26 and the tools built on it; anything AGN in ViSAGE now uses what SAGE26 outputs. Making a cone's photometry again removes these columns, and the older synthesis' own (`DustUmin`, `DustMassCold`, `DustToGas`, `LDust`, `disk_mag_*`, `bulge_mag_*`).
- AGN points in mock images, survey catalogues and fibre spectra, and the AGN rows of a cone galaxy's card.

### Fixed

- Fibre spectra carry the HII regions' emission lines (H-alpha, H-beta, [OII], [OIII], [NII], [SII], through each galaxy's dust), the disk's share inside the fibre at the instrument's resolution; they showed the stars' absorption alone, so star-forming galaxies measured H-alpha in absorption.
- A lightcone built from Launch Mode uses the running ViSAGE for its input check and photometry, not another installed copy (ViSAGE run from a checkout refused a box with SAGE26's SED files as "Haloes only").
- Load a lightcone finds named cones (<folder>/<name>/), also right after switching from Explore.
- No "leaked semaphore objects" warning when ViSAGE switches modes (Explore to Lightcone and back).
- A spectrum plot's credit line (models and dust) wraps instead of running off the right edge.
- A lightcone's rest-frame luminosity functions (and anything else per volume) were 5-10 times low for a cone shallower than the Plotting tab's z range (0-0.2): the volume was the range's, not the cone's. It now stops at the cone's depth, and the tab's range starts at it.
- The colour-magnitude and colour-colour diagrams and the rest-frame luminosity functions were greyed out for catalogues with SAGE26's `Mag_*` (a cone, or a box's SED files): the tab looked for ViSAGE's old `mag_rest_*` names.
- The Survey view (survey catalogue, catalogue export, fibre spectra) works on cones whose light is SAGE26's: with no disk and bulge magnitudes, the total is shared by bulge-to-total stellar mass, as the mock images already did.
- ViSAGE uses its LightSAGE fork everywhere: an upstream checkout follows the fork when ViSAGE finds it (on the HPC menu's update too), the LightSAGE card says "Update needed" until it holds release `visage-11` or later, and a lightcone isn't started with an older one (it can't carry SAGE26's light, or a run without every snapshot).
- SAGEswarm runs with ViSAGE's own Python (where Install put its packages), not whichever `python3` comes first on the PATH.
- A run's elapsed clock keeps counting while the run prints nothing (SAGEswarm's particles), and a run you cancel says "Cancelled." instead of "It stopped with an error (exit code -2)".

- LightSAGE's setup greyed out models, and switched photometry off, by whether they saved star-formation histories; it is now by whether SAGE26 wrote its spectra (`MentariSEDOn 1`, `MentariOutput 2`), which photometry observes.
- The README and the user guide no longer say photometry needs FSPS, and describe running big boxes on HPC: preparing a run, the galaxy cache, level of detail (Draw a sample) and viewing on a CPU node.
- Opening a big box no longer waits on work nothing needs yet (miniUchuu on an OzSTAR CPU node, 194 s before the first frame): the Regions tab counts its region's galaxies only while it is open; in a Slurm job memory is read from the job's cgroup instead of walking every process on the node (1.5 s a call); the trees' cosmology is checked in one tree file, not all of them (512); and the filters' ranges for extra fields come from the first rank file, not all of them.
- No "leaked semaphore objects" warning when ViSAGE closes: its last-resort exit releases what multiprocessing holds first.
- Reading a run's rank files from Python fed on stdin (`python - <<EOF`) reads them one by one instead of failing (worker processes can't load a script with no file).

- A band's magnitude no longer depends on how finely the spectrum is sampled across it: the filter's normalisation is taken on the same samples as the flux (with SAGE26's far-infrared spectra, a few points per Herschel band, it was off by up to 0.35 mag).
- Making a released piece's photometry again finds its histories in `_histories.h5` (the intracluster light needs them).
- HD on a lightcone draws its own face-on dust from SAGE26's `ColdDust` (SAGE26's `TauV_ISM` is at Mentari's random inclination); the card shows SAGE26's A_V.
- HD on a lightcone draws a galaxy's nucleus from SAGE26's quasar-mode accretion, as it does in a box.
- Mock images draw intracluster stars whenever the cone has their magnitudes (they were only drawn on cones that also had AGN magnitudes).

---

## [2.25.1] — 2026-12-12

### Fixed

- Big boxes load much faster: each lhalo_binary tree file is now read once and split by snapshot, instead of being read in full for every snapshot preloaded. A 50-snapshot run used to read its trees 50 times; on a supercomputer, where the trees don't stay in memory, this held up loading the haloes. The haloes are unchanged, and the snapshot cache still bounds memory.

---

## [2.25.0] — 2026-12-12

### Changed

- Environments follow Van Kempen et al. (2024, PASA): **Groups** from three members of at least 10⁹ M☉ (the card gives the membership bin, 3–5 to 40+), **Close pairs** within 50 h⁻¹ kpc on the sky and 500 km s⁻¹ (major or minor, and allowed inside groups), **Clusters** from 10¹⁴ M☉, and the **Field** for the rest. The Environment filter, the selection card, the group card and Find's close pairs all use them. **Isolated** is gone (it is the field); `show only isolated` in the Console now shows the field.
- Lightcones count a group's members around the nearest copy of its central, so groups the cone repeats are no longer merged.

### Fixed

- The model header's snapshot list is now paired with the right redshifts (`snapshot_redshifts` is indexed by snapshot number; `output_snapshots` only lists those written, newest first).

---

## [2.24.0] — 2026-12-02

### Added

- Launch Mode: **MIMIC** ([darrencroton/mimic](https://github.com/darrencroton/mimic)), a framework for building semi-analytic models from modules, has its own card after SAGEswarm. **Clone** and **Install** set it up beside SAGE26 (libyaml and HDF5 checked, a build per package and simulation made on first use). Its SAGE16, SAGE26 and halos-only packages run on the trees already on the machine (mini-Millennium, micro-Uchuu). MIMIC's checkout is never changed.
- MIMIC: **Build a model** shows the package's module library, the pipeline by stage (drag to reorder or move between stages, switch modules off, add or remove them) and the selected module's description, parameters and the properties it uses. Edits are made to the package's own run file, which MIMIC runs as shown.
- MIMIC: **variants** as tabs (each a copy to change and compare), run one after another as separate boxes. The run page's board shows each box's changes, status, galaxies, stellar mass density and quenched fraction at z = 0, their stellar mass functions, and MIMIC's reason if it refuses a model. **Open all side by side** opens them together in Multi-box.
- MIMIC: **Walk the trees** runs a model tree by tree or snapshot by snapshot (MIMIC's horizontal driver). The first snapshot-by-snapshot run on a simulation converts its trees once with MIMIC's own converter.
- MIMIC: the **HOD** and **SHAM** packages (halo occupation and abundance matching). Their galaxy samples are the rows MIMIC doesn't flag as scaffold; HOD's massless galaxies show as neutral points.
- MIMIC output is converted for the viewer (`python -m visage.io.mimic_hdf5`), with a `.par` for its trees. The converted file holds only what MIMIC wrote, under ViSAGE's names; nothing is derived or filled in.
- MIMIC: **lightcones** from MIMIC's SAGE26, SAGE16 and HOD boxes. LightSAGE's page lists MIMIC boxes beside SAGE26 models (Halos only, which has no galaxies, and SHAM, which writes only some snapshots, are listed with the reason and can't be chosen); a cone holds only the box's own fields with LightSAGE's sky positions and redshifts. No photometry: no MIMIC package saves star-formation histories, so choosing one switches photometry off and says why.
- LightSAGE: a fourth ViSAGE patch builds cones from models without SAGE26's disc and bulge star formation rates, cold gas or disc radius, copying those fields only when written (SAGE26 cones are unchanged, field for field). The tools record the patches they were built with and are rebuilt before a cone when ViSAGE ships a new one.
- A model that writes one total star formation rate (`StarFormationRate`, as MIMIC's SAGE16 does) is read as that total: its SFR and sSFR colours, filters, card rows and plots use it.
- `--side-by-side NAME` opens models beside the first at start, as the Launch menu's **+SBS** does.
- SAGE26's card shows its own picture as its icon.
- Plotting: **Grid of the plots** also makes one figure of all the plots made, side by side.
- HD: a model that writes no radio-mode accretion (MIMIC) gets its jets from its radio-mode heating, the same quantity.
- Galaxy fields keep their `Units` from the file, and HD reads merger times by them (SAGE16's are cosmic times in Gyr/h).
- Record: **Capture** chooses **Whole window** (new default) or **View only**. Whole window records the ViSAGE tab exactly as it looks, with panels, top bar and the current info card. The browser records the tab and ViSAGE encodes it.
- Record: **Quality** (Draft, Standard, High, Maximum) sets the recording bitrate, frame size, frame JPEG quality and the MOV's H.264 quality.

### Fixed

- Opening a model: the trees' dots now arrive one by one and twinkle as the trees grow, all there by about when the model is up (as long as the last opening took), instead of all appearing at once.
- Filters: the halo and galaxy dials draw on a page that opens with the panel already open (they stayed blank until the panel was reopened).
- Explore: galaxies with stars but no gas, and galaxies with no masses, now show at box scale (they were drawn invisibly).
- Colour-by, the filter dials and the galaxy card offer stellar mass, SFR, sSFR, cold gas, bulge mass and B/T only for a model that writes them (MIMIC's halos-only and HOD write none).
- Lightcone view: the Photometry tab says when a cone's model saved no star-formation histories (rather than suggesting a re-run); the run page names a skipped photometry stage **No photometry**.
- MIMIC's ID columns (`UniqueGalaxyID`, `UniqueCentralGalaxyID`, `MostBoundID`) aren't offered as filters or colours, as SAGE26's own IDs aren't.
- **Load a previous model** opens DarkSAGE and DustySAGE runs (clicking one did nothing), counts them, and lists the size of the files the viewer reads.
- View-only movies are cropped to the part of the view the side panel leaves clear, so the box sits centred as on screen, not pushed left.
- View-only movies no longer paint an old-style info card on the frames.
- Rotating recordings no longer switch the render window off-screen and back for every frame.

---

## [2.23.1] — 2026-11-29

### Changed

- HD bulges are softer and blend into their discs. A third of the bulge's light spreads over three times its radius, with the total kept. The disc stays at full light twice as far out around the bulge. The bright centre fades smoothly into white instead of clipping to a flat oval with a hard edge. Bar ends fade out sooner.

### Fixed

- HD: barred discs with no bulge no longer have an empty hole in the centre. The bar's mass was taken from a bulge they didn't have, which gave the bulge negative light.

---

## [2.23.0] — 2026-11-18

### Added

- Tracking can isolate what it follows: the galaxy, or the halo and its group, plus contributors when **Only contributors** is on.
- The docs describe the Track panel.
- A **Settings** button (cog) in the top toolbar opens HD quality presets — Low, Medium (default), High and Crazy — or custom values: best quality, memory limit and galaxies per view. The card says what each gives and how much memory HD holds now. Nothing HD holds reaches 4 GB.
- Settings has a **Render resolution** choice for HD on Retina screens: Standard renders HD at the window's size in points, Retina at every screen pixel. Low and Medium use Standard; High and Crazy use Retina. It applies at once; dots and lines keep their size.

### Changed

- The Filters tab has two dials instead of about fifty sliders: one for haloes and one for galaxies. Pick the property from the menu in the middle and drag the two handles round the ring to set its limits, shown in real units (10^x M☉, yr⁻¹, Z☉ and so on). The ring shows where this snapshot's haloes or galaxies sit, lit inside the limits, and spans where they are; a handle at either end means no limit. Every filter you set is listed under the dials: click one to show it on its dial, × to clear it. Find has more room, and its results read in real units too.
- No haze over HD discs: the old disc's smooth light is drawn at a quarter of its light (its exposure unchanged), so arms, star-forming knots and dust stand out on dark space. Within about one disc scale length of a bulge it stays at full light and fades out, so the bulge sits in a soft warm glow rather than as a hard ball. Lenticulars show mostly their bulge and a faint ring.
- A galaxy looks the same at every HD quality: group and light builds use the full build's random arm, dust and gas patterns (keeping the detail their maps hold) and its exposure, so they are no longer drawn about half as bright with different arms. Group and cluster builds take about 2.5× longer.
- Filters tab: the slider sections take the room until Find lists galaxies, then shrink to give it to the results.
- The opening screen's trees have branches that wander between their knots like real limbs, with clusters of leaves at the tips and along the outer twigs.
- HD groups build every galaxy in a view at one quality, so neighbours are drawn alike: the best quality the Settings preset allows whose memory, as measured in a running viewer (about 95 MB light, 220 MB medium and 800 MB full per galaxy), fits its limit. Beyond that, galaxies are drawn as glows. Single galaxies, pairs and triplets are always built at full quality, whatever the preset (a triplet holds about 3.1 GB).
- Sharper HD discs: the disc maps cover 1.3 disc extents instead of 1.6, so disc light, dust and gas are about 1.2× sharper. The full-quality debris volume is 160³ (was 112³).
- The old disc's smooth light follows the spiral arms, rather than lying over them as an even haze. Lenticulars and irregulars are unchanged.
- The HD Components (?) markers sit on the part itself, not just beside a thin arm.
- Faster HD frames with the same look: merger debris is stepped every four voxels, and star fields are skipped far from the star layer.
- Faster HD gas: a pair's close-up with **Gas** on runs about 50% faster (23 to 34 FPS on a Retina Mac at Standard). The wind's and HI disc's detail is skipped where it is too faint to show, empty volumes aren't sampled, a jellyfish's gas volume is skipped with Gas off, and rays only cross the part of a volume that holds anything.
- The thin strands in a jellyfish's tail are gas: they show and hide with **Gas**. Its star-forming knots stay.

### Fixed

- The info card's **Gas** button switches off when HD does.
- HD spirals' disc dust matches their photometry's dust screen again (it had come out a median 9% too dusty since the old light began following the arms).

---

## [2.22.0] — 2026-11-08

### Changed

- HD radio jets take their power from the capped radio-mode accretion. The uncapped field is now only a fallback, used where a snapshot has no radio-loud galaxy of its own.
- HD radio jets, redrawn from the literature:
  - Shape follows jet power: FR I plumes below about 10⁴⁴ erg/s, FR II lobes with hotspots above it.
  - Jets are one-sided from relativistic beaming, and the approaching lobe looks longer.
  - A satellite's jets bend back along its motion through its host's hot gas.
  - Colour runs from blue to fiery with jet power, and each galaxy's plumes have their own outline.
  - With Gas off, only the inner optical jet shows.
- Launch Mode looks like the rest of ViSAGE:
  - The toolbar is a stepper, and it has an update button.
  - Clicking Scan Environment rescans; the separate Rescan button is gone.
  - The background is a field of twinkling stars.
  - The opening screen draws tapered trees.
  - The DustySAGE card shows an HD galaxy.
- Filters tab:
  - Reset is a small button in the panel's top-right corner.
  - The galaxy-type dropdowns sit closer together.
  - Find has no heading, so its results get more room.
- Photometry tab: the Bands dropdown no longer overlaps its heading.

### Added

- Find has seven new presets: radio-loud AGN, brightest quasars, most gas-rich galaxies, biggest ellipticals, most intracluster light, strongest galactic winds and biggest hot atmospheres.
- Find offers only the presets that the loaded model can answer.

---

## [2.21.1] — 2026-11-07

### Added

- HD: radio jets take their power from SAGE26's new `RadioModeBHaccretionMassUncapped` (the radio-mode accretion before it is capped at the cooling rate), where a run has it; older runs keep the capped accretion. Lightcones now carry both, so HD can draw jets there too.

### Changed

- Labels follow SAGE26's corrected units: Cooling and Heating in log10 erg/s, `mdot_cool` and `mdot_stream` in Msun/yr, `g_max` an acceleration per snapshot, `dT` in h^-1 Myr.
- `BulgeRadius` is SAGE26's 3D half-mass radius: mock images, photometric noise sizes, the size survey and HD on a lightcone now draw a bulge's projected half-light radius as 0.752 of it (they used it as the half-light radius, a third too big).
- HD: DarkSAGE's disc rotation is read at 2.2 `DiskRadius`, the disc's physical size (the annuli's own scale radius is much smaller), so massive discs no longer rotate at up to ~480 km/s.

### Fixed

- Colouring and filtering by Cooling or Heating: the values are already log10 erg/s and were logged again, so every galaxy had the same colour and the filter kept everything. The sliders now run from 10^34 to 10^46 erg/s.

---

## [2.21.0] — 2026-11-07

### Added

- HD: the card's Components (?) button marks each part of the galaxy with a numbered marker fixed on that part, and lists them in a key along the bottom of the view, in six colour-coded categories (colour-blind safe), avoiding the card, the rail and any open panel.
- HD: on runs with annuli, the disc's dust is the photometry's star-weighted optical depth, annulus by annulus, for box and lightcone alike, with fallbacks for runs without DarkSAGEMode or DustySAGEMode.
- Docs: HD Components, Illustrated: every part of an HD galaxy rendered on real SAGE26 galaxies beside how it is built.
- HD: types of irregular (patchy clouds, fading, starburst, disturbed, Magellanic barred), lenticular (smooth, barred with a lens and rings, nuclear dust ring, dust lane, disturbed dust) and flocculent spiral (star-forming, massive, fading), each from the galaxy's SAGE26 properties.
- HD: a thick disc, its share of the old disc from the galaxy's rotation speed.
- HD: dust in ellipticals as dark filaments through the core, from their molecular gas or dust.
- HD, with Gas: the disc's ionised gas (glowing clouds and filaments round the star formation) and its molecular clouds, seen by their dust.
- The rail's panels can be dragged by the grip along their top; double-click the grip to put a panel back.

### Changed

- HD: the Gas button now switches between the optical galaxy and the galaxy with its gas. The HII regions' surrounding nebula, a jellyfish's stripped gas and its plumes are drawn with Gas only.
- HD: one HI disc on every run (the flat HI glow on runs with annuli is gone).
- HD: a jellyfish's tail has compact star-forming knots strung along its threads; its plumes are soft gas.
- HD: radio jets only in radio-loud AGN (from 10^42 erg/s), brightest and knotty near the core.
- HD: merger shells and tidal tails carry twice the light (tails ~10% of the galaxy's just after a merger).
- HD: whole galaxies are drawn smooth rather than glittery: stars are drawn one by one only once you zoom in, and an elliptical's field stars and globulars, which no dust dims, at a fifth of their brightness.

### Fixed

- HD: the CGM no longer covers a zoomed-in galaxy as a flat blue screen (it was normalised to the frame drawn).
- HD: discs whose stars are thinner than their dust no longer render almost black, and no disc's dust runs away to an extreme depth when matching its photometry over a big bulge.
- HD: an arm's dust lane dims only what lies behind it, not the near half of the disc.

---

## [2.20.4] — 2026-11-05

### Fixed

- Galaxies whose gas is almost all one kind no longer show as a white ball: each gas layer's glow is also weighted by its share of the galaxy's gas (to the power 0.15, never below 0.65), so a trace of CGM or cold gas in a cluster central no longer adds up with its hot gas to white.

---

## [2.20.3] — 2026-11-05

### Fixed

- Focus no longer washes out the galaxies' glow: the dimming added in 2.20.2 counts only the gas layers, so the gas looks the same with Focus on or off, with Focus's disc and bulge on top.

---

## [2.20.2] — 2026-11-05

### Changed

- Galaxies in the main view glow less: glow strength 1.4 (was 1.7).
- A galaxy whose own layers (gas, and the bulge and disc in Focus) add up past full brightness is dimmed to fit, so cluster centrals no longer burn out to white.
- Focus's bulge and disc layers are drawn at the same weight as the gas layers.

---

## [2.20.1] — 2026-11-04

### Fixed

- Lightcone runs no longer leave their KD-tree (a full copy of the model) in ~/.visage: it is built beside the lightcone in the output folder and deleted when the run ends, fails or is cancelled, and when ViSAGE quits.
- The Plots tab's temporary files are deleted after each run and when ViSAGE quits.
- A recording still going when ViSAGE quits no longer leaves its frames behind.

---

## [2.20.0] — 2026-11-04

### Added

- Export card: export the box, the filtered galaxies, the selected galaxy, its group or the active region, for one snapshot or a range, with a live count of what will be written.
- Dwarf irregulars (HD): galaxies below 10^9.5 Msun are lopsided and clumpy with no spiral arms (Hunter & Elmegreen 2004; Zaritsky et al. 2013; Roychowdhury et al. 2013).
- Record tab: playback Speed and camera Rotate, from presets or typed in (0.01× to 100×; any rate in °/s, negative or "ccw" for anticlockwise).
- HD reads DarkSAGE's rotation curves (disc rotation and shear, pitch from Seigar et al. 2006) and DustySAGE's dust (galaxy and halo dust, Draine 2011).
- Halo card: a History section with when the halo formed (half its mass), how much it has grown since z = 1 and 2, and its last major merger, from the merger trees.
- Halo card: the group's dynamical mass from its members' line-of-sight velocities (Munari et al. 2013), against the true Mvir.

### Changed

- HD uses SAGE26's own disk and bulge radii (DiskRadius, BulgeRadius) for sizes, as the run outputs them.
- HD bars from the disk's stability (Efstathiou, Lake & Negroponte 1982), lengths from Erwin 2005, fewer in gas-rich disks (Masters et al. 2012).
- HD arm pitch from black-hole mass (Davis et al. 2017); disk thickness from Bershady et al. 2010; fast and slow rotators from Emsellem et al. 2011 and Cappellari 2016.
- HD dust from HI + H2 and metallicity (Bohlin et al. 1978; Rémy-Ruyer et al. 2014), with edge-on lanes only above ~120 km/s (Dalcanton et al. 2004); stars behind dust are dimmed.
- HD AGN from quasar-mode accretion over the snapshot step (Elvis et al. 1994); radio jets from radio-mode accretion; hot haloes from X-ray luminosity (Anderson et al. 2015); cold streams from SAGE26's stream inflow (Dekel et al. 2009); winds above the Heckman 2002 threshold.
- HD merger features from the time since the last major and minor merger: tails then shells (Toomre & Toomre 1972; Quinn 1984); stripped satellites leave curved, clumpy streams (Peñarrubia et al. 2008; Küpper et al. 2012).
- HD tidal partners use physical distances and weaken with relative speed (Patton et al. 2013; Ellison et al. 2008).
- HD exposure is lighter, so faint outskirts, tails and streams show.
- Top bar: one playback pill, round step buttons, and a snapshot pill with z, snapshot, scale factor and the Universe's age. Its HD turns on HD with the halo gas; the card's HD and Gas stay separate. Its Gas, speed and rotate controls moved off it.
- Halo and galaxy filters now filter each other.
- Find's pairs and groups select the halo and its group, and HD builds every member.
- Plots with a colorbar keep their axes and labels in the frame.
- Jellyfish tails (HD) look like real ones: faint blue and magenta threads of young stars, some curling, wrapped in CGM-like gas, with long thin blue plumes twisting and fading out.
- Jellyfish tails (HD) where ram pressure strips a disk galaxy on its first infall: a disk, fell in under 1 Gyr ago, more than a quarter of its gas stripped (Gunn & Gott 1972). 15% of satellites in hot haloes on SAGE26, and no ellipticals.

### Fixed

- Turning HD off goes back to Isolate if Isolate was on before.
- Bars fade softly instead of ending in a hard band.
- Panel dropdown labels no longer clip; the Filters headings and Find list fit their panel.
- Find no longer warns on runs with broken gas annuli.
- ViSAGE always stops when told to (Ctrl+C, SIGTERM), even with an HD build still finishing.
- The card and Isolate follow a galaxy through a merger, on to the galaxy it merged into.
- The card keeps Galaxy or Halo + group when its galaxy isn't in a snapshot, so Isolate's group keeps its rings.
- Isolate's camera moves with the galaxy or group from snapshot to snapshot.

---

## [2.19.5] — 2026-11-02

### Fixed

- Isolate's stars no longer show as black dots, on galaxies or the sky, in HD too.
- Isolate's clear patch of sky reaches the whole group.
- Isolate and Go on a halo pull back far enough to show the whole group.
- Isolate keeps the same galaxy or group when the snapshot changes.
- Progress cards for playback, tracks, story renders and model switches show from the start.

---

## [2.19.4] — 2026-11-02

### Fixed

- Hide indicators and the card's Galaxy and Halo + group no longer reset the view or leave Isolate. Only choosing a zoom in the Track panel moves the view.
- Changing a Track option during playback or a build takes effect when it ends.

---

## [2.19.3] — 2026-11-02

### Changed

- The Opening screen's trees have thinner lines and grow faster.

### Fixed

- Whole halo tracks no longer rebuild in a loop for a galaxy whose halo isn't found at some snapshot.
- FoF links stay when indicators are hidden.
- Switching a built track from Whole halo to Galaxy returns to the galaxy chosen, not its central.
- Only contributors counts everything that ends up in the galaxy at the end of the track, as Whole halo does.

---

## [2.19.2] — 2026-11-02

### Fixed

- The info card shows when Isolate, HD and Gas are on again.

### Added

- The info card's 3, 5 and 10 zoom buttons show which zoom is in use.

---

## [2.19.1] — 2026-11-02

### Changed

- The progress card is larger.
- Opening a model shows trees growing in from every side towards its name, joined by threads like the cosmic web.

---

## [2.19.0] — 2026-11-02

### Added

- A new progress card for long jobs, with a ring and an animation for each kind of job: a cosmic web for loading snapshots, a galaxy travelling the web for building a track, orbits for preparing playback, a spiral galaxy for HD and a wave for spectra.

### Changed

- Toggles for what appears in the view say Show and Hide; settings keep On and Off.
- Structure's Dark Matter Haloes and Galaxies headings carry their own Show and Hide, in place of Visible.
- Track's Contributors switch is now Only contributors.

---

## [2.18.0] — 2026-11-02

### Added

- A Track tool on its own rail icon: follow a galaxy or its whole halo through the snapshots of a box, built behind a progress bar and played from the top bar.
- A track carries on through mergers with the galaxy merged into, and waits through snapshots where a subhalo is briefly lost. The view says when a merger happens.
- Track framing (Galaxy, Surroundings, Whole box) with zoom buttons that act at once, and switches for Indicators, FoF links (the group and lines to its central) and Contributors (only the galaxies that end up in what is followed).
- Tracks save as GIF, MOV or PNG sequence, several at once.
- Record Movie can save several formats at once.
- Screenshots use the same file types as Plotting: PNG, PDF, JPEG and SVG.

### Changed

- One look for controls across the panels and the info card: solid cyan for main actions, dark red for danger, thin outlines for the rest.
- Dropdowns are plain rows with white values, labels in the colour of their section, and a black list with a thin edge.
- Text boxes are a line underneath; X, Y and Z labels in Regions are cyan.
- Toggles read On or Off beside a dot, close to their label, and the whole word and dot can be clicked.
- Choices such as Sphere, Box and Slice are dots.
- Slice's Position and Thickness are on separate rows.

### Removed

- Screenshot's TIFF output.

### Fixed

- Saved GIFs no longer show contour lines in soft glows: dithering never took effect. All frames now share one palette.
- A galaxy with GalaxyIndex 0 stays selected across snapshots and is named by its index.

---

## [2.17.0] — 2026-11-02

### Fixed

- Load existing finds a run whose `.par` has a different name from its output folder, by the `.par`'s `OutputDir`.
- Dusty and Dark 'n Dusty, Radial profile and Rotation appear on lightcones that have the fields.
- The HD HI glow no longer shows as a flat square where a disc's annuli end above its threshold.
- HD discs fade softly instead of ending at a rim.
- Lightcone luminosities in erg/s (`LAGN`, `LineLum*`) keep their values; they overflowed to infinity when read.
- Reset Camera puts everything back to default, leaving HD and Isolate, and clearing filters, selection and regions.
- HD group members are drawn at their real size, in true proportion to each other.
- HD group members keep more of their detail next to a bright central.
- HD group members show as galaxies at a distance, not as bright dots.
- HD jellyfish tails are clumps of young stars streaking off the disc over a faint glow, each set by the galaxy's cold gas, sSFR, gas fraction, ram pressure and time since infall.

### Added

- The card lists a galaxy's ICS mass.
- Find has a Galaxy ID option: type a GalaxyIndex and Go.
- A Regions tab, the same in box and lightcone modes, in place of Coords and Box: spheres, boxes, slices that can sweep through the volume, and selections by lasso, rectangle or click, with live counts, a Go button and named regions saved with each model.

### Changed

- Rotation shows stars and gas as velocity maps above the rotation curve, each map framed on its own, with Gaia-style colours, contours and orbit streaks.
- The dark background switch is now Dark mode, in the Plotting tab above Make plot, on by default. It also sets radial, rotation and spectrum figures.
- Tighter spacing for the galaxy and mock-image checkboxes.
- The selection card and pop-outs have a new glass look, matching Launch Mode.
- Tabs moved to an icon rail on the right, opening a floating glass panel that a second click closes. Rail and panel float over the view.
- The top bar has Export, Fly-through and updates beside playback.
- ViSAGE opens with the side panel closed and the box or lightcone centred in full view. The view moves over when the panel opens.
- Reset keeps the tab you are on.
- Drawn boxes, spheres and slices have a move icon at their centre. Drag a box's face or a sphere's rim to resize; what you drag lights up.
- Structure and Filters dropdowns show the chosen value in the haloes' or galaxies' colour.
- Show info is gone from the Structure tab: use Info on the icon rail.
- Structure heads the galaxy Colour by list, ruled off from the properties.
- Dusty and Dark 'n Dusty take the top and bottom halves of plasma.
- Go, Info, Focus, Isolate and Box Centre sit at the bottom of the icon rail. Go is new there, and flies to the selection.
- A new look throughout: pill dropdowns and switches.
- Masses and units are typeset with subscripts and superscripts, in the app and on its figures.
- The Plotting tab has dividers between its steps, and file formats are switches.
- The Filters tab gives the Galaxy type dropdowns less room and the sliders more.
- Properties have one name, symbol and unit everywhere: Colour by lists, Filters, the card, plots and axis labels. Units are written as km s⁻¹, M☉ yr⁻¹ and h⁻¹ Mpc.
- The Plotting tab runs in steps: choose plots, choose galaxies, set the look, make.
- Haloes are named by `SimulationHaloIndex`, on the card, when typed and in the Console, not by their row in the loaded list.
- The Isolate backdrop uses the mock images' real stars, with their own colours and brightnesses.

## [2.16.0] — 2026-11-01

### Added

- SAGE26's `DarkSAGEMode` and `DustySAGEMode`: Radial discs and Dust toggles in Launch Mode, and a Discs & dust section in All settings.
- Runs with their own dust use it: `ColdDust` in the photometry, a screen per annulus with `DiscDust`, and new stars placed by `DiscSFR`.
- Dust plots (mass function, dust-to-gas, dust-to-metals, reservoirs, cosmic density, made and destroyed) and Discs plots (half-mass radii, stacked profiles, gas metallicity gradient), with Beeston+18, Rémy-Ruyer+14 and Lange+15.
- A 2x2 Radial profile with dust, metals, rotation and dispersion, a Rotation map of stars and gas, and the run's dust on the card.
- HD from annuli: dust by radius, disc height from `VelDispStars`, arms that fade where Toomre Q says the disc is stable, and a faint HI glow with Gas.
- On a lightcone with annuli: inclination from the stellar disc, the light inside a 3 arcsec fibre, HI line widths, an HI Tully-Fisher plot, and mock images drawn from each annulus's light in each band.
- Structure tab: Dusty and Dark 'n Dusty checkboxes, on runs with the modes. Dark 'n Dusty lays an ellipse over each galaxy, tilted to its `SpinStars`, with a bulge core and its gas disc at the real size against the stars.
- Dark 'n Dusty draws ellipticals tilted to their merger bulge's spin, sized by its radius, flatter and sharper the more it rotates; HD flattens them by the same rotation.

### Changed

- HD draws every disc at the model's own `DiskRadius`, not the size-mass relation.

### Fixed

- HD bars fade smoothly from the centre, shorter and rounder, where they read as a lit rectangle.
- The `.par` template had tags SAGE26 no longer reads, so a new `.par` stopped at startup.
- Patches to LightSAGE were skipped, reported as not fitting, when `git` wouldn't run from bash.
- The LightSAGE build script reports a failed build as one.
- A patch rotates `SpinGas` and `SpinStars` with the box tiling.

## [2.15.0] — 2026-11-01

### Added

- DarkSAGE and DustySAGE in Launch Mode, on a split card: clone, install, run and load, with their binary output converted for ViSAGE. Their code isn't changed.
- A Radial profile plot for DarkSAGE galaxies, H2 fraction and dust-to-gas colouring.
- LightSAGE refuses DarkSAGE and DustySAGE output.
- A Plotting tab: SAGE26's Local and History plots with observations, plus Observed plots for lightcones, for the whole catalogue, a sphere, a box or a group, with the Filters and Environments applied. Median and 1σ or each galaxy, colour by a property, log or linear axes, limits, dark background; PNG, PDF, JPEG, SVG.
- HD draws DarkSAGE discs from their real radial profiles, and DustySAGE dust from its real dust mass.

## [2.14.0] — 2026-10-31

### Added

- HD on a lightcone takes its light from the photometry by component: disk, bulge, Halpha, AGN and intracluster stars, with SAGE26 radii.
- AGN continuum (Shen et al. 2020) above 1% Eddington, as a point source in images and in spectra and survey catalogues.
- Intracluster stars from SAGE26's own mass and metals, with an option in the Image view.
- Mock images use measured PSFs, and sky noise from many real fields.
- Mock SDSS fibre spectroscopy (**Make fibre spectra** in the Survey view, or `python -m visage.sed.spectroscopy`): disk and bulge light in the fibre, instrument resolution, real sky noise, and measured lines and Dn4000.
- Redshift-space group finding after Van Kempen et al., with calibrated virial masses and scores against true haloes; exported catalogues carry each galaxy's group.
- Survey sub-panel in the Photometry tab: SDSS Main and GAMA selections with Petrosian and fibre photometry, exported as FITS or CSV.
- Mock images: random patch of sky, a sky brightness checkbox, optional SDSS stars, and JPEG and PDF output beside the default PNG.
- **Intergalactic absorption** (Madau 1995) in observed-frame magnitudes
  and spectra.
- **Survey noise** (`--noise`, on by default in the LightSAGE flow):
  `flux_obs_*` and `fluxerr_obs_*` in µJy, from each survey's depth and
  the galaxy's size. `python -m visage.sed.noise` adds them to an
  existing cone.
- **Each star-formation bin has its own metallicity** in photometry and
  spectra, from SAGE26's `MHMetalsDisk` and `MHMetalsBulge` (`SaveFullMH`).
- **AGN luminosities follow a quasar light curve** (Hopkins & Hernquist
  2009) from a burst placed uniformly in its step, in place of the mean
  over the step.
- **Moffat PSF** for ground-based mock images, in place of a Gaussian.
- **Mock images can add galaxies beyond the cone** from a deeper lightcone,
  in a new **Image** view of the Photometry tab.
- **Mock images for every survey:** Euclid, Roman, HST, VISTA, UKIDSS,
  Spitzer and Herschel join the others, each with its published depths.
- **Survey catalogues** (`python -m visage.sed.survey`): Petrosian and fibre
  magnitudes from each galaxy's disk and bulge, the SDSS Main Galaxy Sample
  and GAMA selections with fibre collisions, written as FITS tables.
- **Infrared SEDs follow each galaxy's dust temperature:** U_min comes
  from its L_dust / M_dust, saved as `DustUmin`.
- **Spectra show the AGN's narrow lines,** as `LineLumAGN_*` through the
  dust.
- **Source shot noise** in SDSS and LSST mock images.

### Removed

- HD models in mock images.

### Fixed

- Mock image colours no longer depend on the cone's own galaxies, so a model's colours show as they are.
- Mock bulges take real SDSS axis ratios, not one fixed value. Saturation limits are per band, from published values.
- SDSS Main selection uses its published bright cuts. GAMA has no bright limit.
- Mock images: one colour renderer for mock and real data, WISE in W1 and W2, and bleed trails from saturated stars.
- Mock images: sky noise per pixel measured from real SDSS, DECam, Pan-STARRS, Euclid, GALEX, Spitzer and H-ATLAS data.
- Mock images: diffraction spikes from each mirror, shot noise in DES and space surveys, and real 2MASS stars at the bright end.
- Mock images: stretch from the mean channel noise, beam-correlated noise in WISE and Herschel, shared SPIRE confusion noise, and starlight-balanced Spitzer colours.
- Mock images: sky noise is drawn per pixel in every survey, not as one value per band; UV, mid and far-infrared surveys are shown in noise units; JWST has CEERS depths.
- **Star-formation histories from current SAGE26:** since its snapshot-lag
  fix, bin k holds the stars formed up to snapshot k. Photometry, spectra
  and HD galaxies read it as the step after, so the newest stars were
  taken to be 0.1 Myr old, far too bright and with huge emission lines.
  Both layouts are now read correctly. Cones from such runs need their
  photometry re-run.
- **Lightcone builds stop on stale rank files** left by an earlier SAGE run
  with more MPI ranks, which gave duplicated galaxies with empty new fields.
- **Dust attenuation follows Dusty SAGE's default model:** a Trayford et
  al. (2020) screen from each galaxy's dust surface density and birth
  clouds from its dust and gas (Lagos et al. 2019), replacing the slab.
  Hα and Hβ are far less over-attenuated. `TauV_BC` is new.
- **AGN narrow lines need gas:** galaxies with no cold gas have none.
- **Dust in the most HI-rich disks:** above log M_HI ≈ 10.3 the HI disk's
  size jumped, dropping τ_V about fourfold. Cones need their photometry
  re-run for this.
- **Mock images:** a false bright spike at the centre of a selected
  galaxy's bulge when the image was an odd number of pixels wide; galaxies
  just outside fine-pixelled fields no longer lose their light; bright
  cores keep a gradient; NIRCam colour balance.
- Zero-spin galaxies keep the same random inclination in a spectrum as in
  the cone. `disk_mag_*` and `bulge_mag_*` descriptions name their band.

## [2.13.0] — 2026-10-27

### Added

- **Spectra in LightSAGE mode**: *Make spectrum* in the Photometry tab
  makes the selected galaxy's observed-frame spectrum with the cone's own
  photometry settings, its catalogue magnitudes marked on it. It opens in
  a Library card and is saved in `sage_library/spectra/` (PNG + CSV),
  with a progress card (and Cancel) while it builds.

### Fixed

- **Nothing is left running after ViSAGE stops**, however it stops (the
  close button, Ctrl+C, closing its terminal, `kill`, even a crash or
  `kill -9`): HD and spectrum workers, wizard builds and runs, Console
  shells, ffmpeg and pip, each with everything it started. Cancelling a
  wizard run stops it outright if it ignores the interrupt for 10 s.
- **The HD build card's Cancel button** did nothing (only Esc worked).

## [2.12.1] — 2026-10-25

### Fixed

- **AGN luminosities in lightcone photometry** were too high by 1/h
  (×1.37 Millennium, ×1.48 microUchuu): SAGE26's time step `dT` is in
  h⁻¹ Myr, not Myr. Re-run photometry on existing cones to update
  `LAGN`, `EddingtonRatio` and the AGN lines.
- **HD bulge colours** in older SAGE26 outputs, whose bulge
  star-formation history missed the stars mergers and disk instabilities
  moved into the bulge: the history is topped up to BulgeMass, as the
  photometry does (fixed SAGE26 outputs are unchanged).
- HD no longer draws a quasar nucleus for a black hole that has just
  formed with a tiny mass (under 10⁴ M☉ accreted in a step).

### Added

- Radio-mode AGN power from SAGE26's new `RadioModeBHaccretionMass`
  (`Heating` is still used for older outputs).
- The card marks an Eddington ratio "black hole born this step", which
  only reflects the step's length.

---

## [2.12.0] — 2026-10-25

### Changed

- **HII regions** (HD): small crisp knots in a faint nebula, every one
  as sharp close up as the brightest (no blurry blobs), and dimmer. Each
  is coloured between pink (metal-poor) and orange (metal-rich) on its
  own: the galaxy's gas metallicity sets which dominates, an abundance
  gradient (Sánchez et al. 2014) makes the inner disk oranger, and each
  region scatters about that.
- **Jellyfish tails** (HD): far fewer (7% of satellites in hot haloes, 2%
  strong, was 54%; observed jellyfish are a few per cent of cluster
  galaxies), and fainter: gas in the galaxy's own HII colour (no longer
  red) with blue star-forming knots.
- **Lightcone Coords tab** has the box and slice controls (bounds, Draw
  Box, Use Current View, Zoom) above the sphere, starting from the
  cone's own extent.

### Removed

- The selection card's **HD mock** button (HD+mock images stay in the
  Photometry tab: its mock image's "HD galaxies" option).

---

## [2.11.0] — 2026-10-25

### Added

- **HD in Lightcone Mode, as an observer sees it:** each galaxy at its own
  redshift, with its star-formation history and spin, framed along the
  line of sight from the cone's apex (the inclination its photometry
  used); dimmed and reddened by its photometry's own dust (Charlot & Fall
  optical depth and curve), and its overall colour matched to its observed
  g, r, i magnitudes. Works with any photometry: none, without dust, one
  dust screen, or each galaxy's own dust.
- **HD mock:** a survey image of the selected galaxy from its HD model
  (card button; "HD galaxies" for the Photometry tab's mock image): the
  galaxy and other resolved galaxies in the field from their HD models,
  scaled to their magnitudes, with the survey's pixels, seeing and noise.
- **The card in a lightcone:** redshift, distance, apparent and absolute r,
  rest g − r and A_V; All properties adds sky position, dust, emission-line
  fluxes, AGN and dust luminosities and every magnitude.
- **Group section on the card** (Halo + group): halo mass and radius,
  members, velocity dispersion, stellar-mass and magnitude gaps (fossil
  groups), quenched share, intracluster light and hot gas. Every member
  is listed (scroll).
- **Resolved haloes** setting on the SAGE26 and LightSAGE setup screens
  (and `--min-particles`): the halo and stellar mass cuts follow the
  simulation's particle mass, per snapshot (per shell in a lightcone).

### Changed

- **Group names by halo mass:** Cluster from 10¹⁴ M☉, Group from 10¹³ M☉;
  below that Small group / Pair / Isolated by members of at least
  10⁹ M☉.
- **HD draws up to 100 members** of a group or cluster as models (was 40);
  the rest are glows, and Go on one builds it as an extra.
- **The HD build card's bar moves** with the build (each model, jellyfish
  tails, then the GPU), including builds already running in the
  background.
- **Galaxies are named by SAGE's GalaxyIndex** everywhere (card, members,
  Find, Console); `go to galaxy N` and typed numbers take a GalaxyIndex.
- The "Opening …" page no longer says ViSAGE is restarting.

### Fixed

- Lightcone HD drew every galaxy at the first snapshot's redshift, in a
  random orientation, without its star-formation history.
- Lightcones whose snapshot list file isn't found dated every snapshot
  before the cone at the cone's redshift (now from the redshifts in the
  cone's header); lightcone halo masses used h = 0.73 whatever the
  simulation's; Omega_m now from the header.
- FOF groups in a lightcone gathered the copies of a group from every box
  tile (and both sides of a snapshot shell); moving the redshift slider
  could jump the selection to another copy.
- Re-running photometry with another dust setting left HD and the card
  using the old dust columns.

---

## [2.10.0] — 2026-10-25

### Added

- **Mock survey images** (Photometry tab, lightcones with photometry):
  the sky around the selected galaxy (or the cone's brightest) as SDSS,
  DES, Pan-STARRS1, LSST, 2MASS, WISE, GALEX or JWST NIRCam would image
  it: each galaxy's disk and bulge at its own size, inclination and
  colours, the survey's pixels and seeing, and, at survey depth, its sky
  noise (depths and seeing from each survey's papers). Saved as PNG and
  FITS (one band per extension, nanomaggies, with WCS) and opened in the
  Library viewer.

### Changed

- **Launch Mode has a new home screen:** three big picture cards
  (SAGE26 with its logo, LightSAGE with a real lightcone, SAGEswarm),
  each showing whether it's installed, and a Load a previous model
  button. No startup scan text. Each tool opens its own screen with big
  Run, Load existing (SAGE26, LightSAGE), Install, Check for update and
  Clone / Re-clone buttons; the terminal appears only while one of them
  runs, with a way back to that tool's screen.
- **Setting up a run** is a screen of big choices: SAGE26's simulation
  (each .par, with its box and snapshots) and physics switches (described
  by the .par's own comments); LightSAGE's source model, sky-and-depth
  presets, surveys and light options; SAGEswarm's observations to match,
  search effort and free parameters. Every value of the file is under
  All settings, grouped into sections with a search. The run name sets
  the output (SAGE26: a .par and output folder of that name).
- **Runs show their progress:** the stages, a progress bar and time left
  read from each tool's own output, and Cancel; below them one black
  panel: the terminal itself (2/3) beside what the run is making (1/3): a SAGE26 box
  filling with galaxies, or a lightcone filling outwards from the
  observer, in step with the run (frames drawn once from a Millennium
  run and the microUchuu lightcone), or SAGEswarm's newest plot of each
  constraint, sized to share the space. The terminal runs commands at
  its own width, and is never narrower than 140 columns (SAGE26 redraws
  its banner and progress bar in place, up to 138 columns wide; a
  wrapped line made the frames pile up in narrower windows): its font
  shrinks to fit, and in a box too narrow even then long lines are cut
  off at the edge instead of wrapping. Its size doesn't change while a
  command runs; it draws block characters edge to edge (canvas
  renderer), so SAGE26's banner reads as in a normal terminal; and its
  output is delivered without loss (each piece carries its position, and
  a browser that falls behind asks for what it missed) instead of
  resending the whole history with every piece. When it
  finishes: Open in Explore / Open in Lightcone view.
- Every Launch Mode page past the home screen is centred, with black
  space around it and no outline, sized to the window (no scrolling),
  its titles, cards and buttons centred, in one font, Space Grotesk,
  which now ships with ViSAGE (SIL Open Font License). The home
  screen's three cards are bigger.
- **Install and Clone run on their buttons:** the button shows the step
  and the latest output line, then the result (a failed one opens the
  output). Install: SAGE26 downloads the Millennium trees on a first
  install and compiles; LightSAGE installs CMake, Boost and HDF5
  (Homebrew on macOS, apt in WSL), the photometry packages (fsps,
  astropy) and the FSPS stellar libraries (into ~/.visage/fsps when
  $SPS_HOME isn't set), then builds its tools; SAGEswarm installs its
  Python packages. Clone fetches a fresh copy (the old one moved aside)
  and installs it.
- Run pages: SAGE26's progress has a bare tree branch across its tile,
  growing from its base to its tips; SAGEswarm's iterations are a bar
  of rounds and its particles one circle each, filling as they run.
- Setup warns when the run's name is already a model or lightcone
  (running replaces its output).
- **SAGE26 can run under MPI:** Run on 1 process, or 2, 4, 8 ... up to
  the machine's cores (`mpirun -np N`), offered when mpirun is there and
  SAGE26 was built with MPI (otherwise it says why). The run page waits
  for every process to finish.
- The setup screen and All settings always agree, in all three tools:
  the run's name is its output folder (SAGE26 OutputDir; LightSAGE
  OUTDIR / OUTFILE; SAGEswarm OUTPUT_PATH), updated as you type and read
  back when changed in All settings; switches, presets and search effort
  follow either screen.
- Load a previous model (home screen) lists lightcones as well as SAGE26
  models.
- The SAGE26 picture (home card, SAGE26 screen) is the whole logo at full
  resolution, no longer cropped and enlarged; the pictures are
  version-tagged so a browser doesn't keep an old one.
- The full-page terminal (a failed install's output, Windows' Linux
  build tools) is in the new style, without the old outline and corner
  logo.
- Explore's Launch menu starts with SAGE26, LightSAGE and SAGEswarm, each
  opening on its own screen, then Setup Wizard (the home screen).
- Model and lightcone pickers are big buttons (size, date, galaxies);
  lightcones in any `sage_outputs/` folder are found. Check for update
  works on its button and turns into Update when behind.
- Photometry filters are named by survey ("SDSS g", "2MASS Ks", "IRAC
  3.6 µm") and listed blue to red, observed then rest frame; SDSS r is
  the default.

### Fixed

- Launch Mode on its own page loaded visage.js without a version tag, so
  browsers kept running a cached old copy after an update: no automatic
  reload when opening a model and no terminal on the run page. It's
  tagged now (as Explore's is), and so are the box / lightcone frames.
- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- The standalone Launch Mode page sat 64px down (a blue band at the top,
  its bottom off-screen).
- Open in Lightcone view after a build shows Opening and reloads the page
  by itself, as the lightcone picker does.
- Opening a model restarts the same copy of ViSAGE that's running (it
  ran whichever `visage` was first on the PATH, which can be another
  install).
- Switching models from the Launch menu reloads the page by itself, with
  an Opening card while ViSAGE restarts.
- A lightcone fills the view when it first opens (it was framed to the
  default window size and cut off by the side panel).
- Recording a movie no longer stays on "Encoding…" after the file is
  written.

## [2.9.0] — 2026-10-24

### Added

- **LightSAGE photometry is on by default, with survey presets**
  (GALEX, SDSS, 2MASS and WISE on; DECam, Pan-STARRS, LSST, Euclid,
  Roman, JWST, HST, VISTA, UKIDSS, Spitzer and Herschel to choose) in
  place of per-band checkboxes; older run scripts are migrated.
- **Disk and bulge magnitudes** (`disk_mag_*`, `bulge_mag_*`) from each
  component's own star-formation history.
- **Dust re-emission:** each galaxy's absorbed starlight comes back in the
  infrared (Draine & Li 2007 spectrum, energy balance), so WISE, Spitzer
  and Herschel magnitudes include it; `LDust` is the total.
- **Emission lines** ([OII], Hβ, [OIII], Hα, [NII], [SII]: luminosities
  with and without dust, and fluxes) from each galaxy's HII regions
  (Gutkin et al. 2016 models; ionisation parameter from its specific SFR,
  metallicity and density, Kashino & Inoue 2019) and from its AGN
  (SAGE26's quasar- and radio-mode accretion through the Feltre et al.
  2016 narrow-line-region models, coupled as Hirschmann et al. 2017).
  On by default.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **LightSAGE lightcones: galaxy spins** are now rotated with the box
  tiling, as positions and velocities are, so each galaxy's inclination
  to the observer is right (a ViSAGE patch to the LightSAGE tools, applied
  only while building them).
- **LightSAGE builds again on macOS with Command Line Tools 27** (a patch
  to its sort iterator for the newer C++ library).

### Changed

- **LightSAGE photometry** follows each galaxy's star-formation history
  properly: history bins spread over their real time span, the mass
  formed rather than what survives (÷ (1 − R)), a Chabrier IMF as SAGE26
  assumes, smoothly interpolated metallicity, and K-corrections at each
  galaxy's own observed redshift with peculiar velocities in the distance.
  Optional dust from each galaxy's own cold gas and metals (a Dusty-SAGE
  equilibrium) in birth clouds and a diffuse disk seen at its inclination
  (Charlot & Fall 2000), solved for the dust-to-metal ratio so gas
  inflow and outflows dilute dust and metals alike. Dust is now on by
  default in the LightSAGE flow (`SED_DUST_MODEL`: `charlot_fall` or the
  old fixed `calzetti` screen). The settings used are recorded in the
  file; the method and references are in Lightcone Photometry.

## [2.8.7] — 2026-10-22

### Added

- **Components (?) button** on the selection card (HD, Galaxy context):
  labels the parts of the galaxy in gold, with leader lines around all
  four edges of the view (black where they cross bright areas), like an
  annotated galaxy portrait: black hole, bulge, bar, ring, arms,
  star-forming regions, dust lanes, merger debris, ICL and (Gas on)
  wind, jet, HI disk, cold stream and hot halo. Only what the galaxy has
  is labelled, the labels follow the view and keep clear of the card.

### Changed

- **HD star-forming regions are Hα pink**, pink in metal-poor gas to
  orange in metal-rich, gathered into complexes along the arms: richer
  where star formation is denser, bigger in gas-rich disks.
- **HD intracluster light reaches into the halo** with scattered
  stripped stars, its brightness following the ICS mass, so ICL-rich
  clusters and groups show it and others barely do.
- **HD spiral arms have dust lanes:** thin, streaky dark lanes along the
  arms' inner edges, darker the larger the galaxy's dust column (H₂, HI
  and gas metallicity), so gas-poor disks have almost none.

### Removed

- **HD streams feeding the intracluster light.**

## [2.8.6] — 2026-10-22

### Changed

- **HD is ready before you press it.** A moment after you select a
  galaxy, its HD is built in the background, so pressing HD takes about
  0.1 s instead of a few seconds. With HD on, the same galaxy is built at
  the neighbouring snapshots too, so stepping through time in HD is
  instant once the slider settles.
- **Snapshots load behind a card.** Every snapshot is loaded into memory
  up front, with a progress bar over the view (microUchuu: about a
  minute), so moving through time is instant afterwards. **Continue
  now** lets the rest load in the background. Playback and story
  pre-rendering show their progress on the same card, instead of a chip
  in the toolbar.
- **HD gas is cheaper to draw.** Its noise (clumps, filaments,
  streamers) is baked once into a texture instead of worked out every
  frame: the gas costs about half as much per frame (a windy disk ~16 ms
  instead of ~20-26 ms at 1600×900 on an M4), with the same look.

### Removed

- **The "In HD" line** on the selection card.

## [2.8.5] — 2026-10-22

### Added

- **HD extended HI disks** (Gas on): a faint, clumpy gas disk well past
  the stars, sized by the galaxy's HI mass, warped in satellites.
- **Cold streams follow the cosmic web:** two come in along the
  filament toward the biggest halo within 4 Mpc/h, the third from the
  next biggest, so HD lines up with the large-scale view.
- **Hot-halo colour by temperature:** magenta in small haloes, violet
  in groups, ice-blue in rich clusters, hotter at high z.

### Changed

- **HD follows the catalogue and redshift more closely.** Hot-halo
  brightness follows its gas mass, baryon share and redshift, and its
  shape the halo's concentration. Cold streams are narrower, brighter
  and reach deeper at high z. Winds follow the SFR surface density and
  Vmax, with opening angles that no longer all saturate. Jets scale with
  black-hole mass and the AGN-heated radius. The ICL keeps brightening
  with ICS / M\* and grows with Rvir. Merger debris fades faster at
  high z. Clumpy disks are decided by redshift, gas fraction and
  turbulence rather than chance. Bars, peanuts and pseudo-bulges take
  their shape from the bar fraction, gas fraction and σ/Vmax.
- **HD galactic winds** are a hollow cone with a few thin streamers, in
  Hα red, drawn in 3D: no more faint sphere when the galaxy is seen
  face-on, and no hard edge where the wind met the edge of the gas.
- **HD radio jets** are a third fainter.
- **HD nuclear rings** have only a hint of dust: the dark circle around
  the ring and the bar's dust lanes feeding it are faint and soft, and
  the lanes fade out at their ends.

### Removed

- **HD Hα cooling filaments.** In SAGE26 they only ever arose around a
  few disk galaxies, where they read as streaks across the disk.

## [2.8.4] — 2026-10-22

### Added

- **`visage --diagnose`** runs a performance check (machine and versions,
  the GPU OpenGL actually uses, frame render / readback / encode times at
  typical and large window sizes, an HD galaxy, and with `--par` your
  model) and writes it to `visage_diagnostics.txt`. With `--par` it also
  opens ViSAGE in your browser and checks that the browser keeps up while
  the view turns and while you drag it, at JPEG quality 100 and 95
  (`--no-browser` skips this). `--perf` also reports how late the server
  handles events.

### Changed

- **On Windows, frames are sent at JPEG quality 95** instead of 100: they
  look the same (mean difference under 1/255) at a third of the size, so
  the browser keeps up with a drag instead of falling seconds behind.
  `VISAGE_JPEG_QUALITY` (50–100) sets it.
- **Go and Isolate** put the camera 3 Mpc/h from the selection (the galaxy,
  or its halo and group); leaving HD lands there too. Go inside HD still
  flies to the galaxy in close-up.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **No more lag after you stop dragging.** Mouse drags no longer queue
  frames: while more than two are still on their way to the browser, a
  drag skips its frame and the next one shows the latest view. On a
  slower machine or link the view drops frames instead of replaying a
  backlog after the mouse has stopped. The browser also reports when it
  has shown each frame, and the view waits for it before sending more.

## [2.8.3] — 2026-10-22

### Added

- **HD colours from the star-formation history.** For runs with SAGE's
  `SaveFullSFH 1`, each galaxy's disk and bulge histories are summed as
  stellar populations of known age: colour and light per unit mass
  follow age as well as metallicity. Young disks are bluer, recently
  quenched (post-starburst) galaxies turn white-blue, a rejuvenated bulge
  stands out from its disk, and intermediate-age (0.1–1 Gyr) clusters
  spread through the disk. Runs without a saved history are unchanged.

- **HD follows the galaxy through time.** Changing snapshot rebuilds HD for
  the same galaxy (by GalaxyIndex), keeping the view, instead of leaving
  HD.
- **"In HD" on the selection card:** what HD draws for the selected
  galaxy (arm class, bar, bulges, rings, star formation, merger debris,
  ICL, gas).
- **Reverse colormaps.** A Reverse box beside each colormap dropdown in the
  Structure tab flips the colormap (matplotlib's `_r`); it is saved with
  each box's settings.

### Changed

- HD nuclear rings are a faint, diffuse band instead of a thin, bright
  ring.
- HD follows the card's switch: in **Galaxy** context it draws just the
  selected galaxy (at its true size; its group still sets its tidal
  features and jellyfish tail), in **Halo + group** context the whole
  group.
- **Go and Isolate frame the selection the same way,** at the distance Go
  uses inside HD (the galaxy at its normal-view size); a halo with its
  whole group in view. Leaving HD lands on the same view.
- Stepping through a group's members, going up to its central and clicking
  a member in the card's group list fly the view to that galaxy (in HD of
  one galaxy, HD rebuilds for it).
- **Rings follow the context:** the galaxy alone in Galaxy context, every
  member alike in Halo + group context.
- **Clear indicator is now an on/off switch** (Clear / Show indicator)
  that holds through HD, Gas and new selections.
- HD finishes uploading to the GPU behind the build card, so the first
  frames after it closes are smooth (the first frame took ~0.4 s).
- HD builds use about 40% less memory (light maps in half precision), so
  the cache of recent builds holds more; star-formation histories are
  read only for the galaxies HD and the card need, not binned on every
  snapshot load.

## [2.8.2] — 2026-10-21

### Changed

- HD draws only the selected galaxy's group: no more background
  cosmic-web glows (every galaxy out to 12 Mpc/h) and no neighbouring
  galaxies outside the group. Tidal features within the group remain.

## [2.8.1] — 2026-10-21

### Changed

- The info (**i**) button now sits to the left of Focus.

## [2.8.0] — 2026-10-21

### Added

- **HD mode.** The **HD** button (next to Isolate, and on the selection
  card) replaces the selected galaxy with a detailed 3D model built from
  its SAGE properties, ray-marched on the GPU:
  - disk or elliptical, several spiral-arm classes, bars and peanut
    bulges, classical and pseudo-bulges, star clusters, HII regions and
    dust;
  - merger shells and tails, intracluster light, and an AGN nucleus;
  - sizes, disk thickness and clumpiness that follow redshift.

  If the galaxy is in a pair, group or cluster, every member is drawn at
  its own place and spin, at the size it has in the normal view. The
  surroundings come too: nearby massive galaxies in HD, and the cosmic web
  out to 12 Mpc/h as glows. Close pairs and galaxies merging before the
  next snapshot raise tidal bridges and tails, and satellites show
  ram-pressure tails and stripping. Double-click picks galaxies inside HD.
  **Esc** (or HD again) returns to the normal view.
- **Jellyfish satellites.** Ram pressure in a hot halo strips a satellite's
  gas into a pink Hα tail with blue star-forming knots. The tail is brightened
  to undo the group's shared exposure, so it shows next to a bright central;
  the ram pressure also strips part of the satellite's own CGM. Tail strength
  is calibrated on SAGE26: about a quarter of satellites in hot haloes get a
  tail, about 1% a full one.
- **HD gas.** The card's **Gas** button gives every member of the group
  its own halo gas: CGM with cold streams, hot gas with X-ray cavities,
  winds, radio jets and Hα filaments. It is off by default.
- **HD builds** run in background workers, with a progress card and a
  **Cancel** button (or Esc). The workers start and the shaders compile a
  few seconds after launch, and recent builds are cached (within a tenth
  of RAM), so turning HD off and on again is immediate.
- **Selection card** (the **i** button beside Focus, or **Show info** at the
  end of the Structure tab):
  - properties, with every field on demand;
  - the host halo (the one the central sits on), and the group's members;
  - Go, Isolate, HD and Gas, and a **Galaxy / Halo + group** switch that
    sets what Go, Isolate and Focus act on.
- **Following a galaxy:** the selection follows the galaxy through
  snapshots by its GalaxyIndex.
- **Browsing:** previous / next group member, up to the central, the
  nearest galaxy (flies there, with amber rings on the next nearest), and back / forward history. These are on the card and on
  keys: `[` `]` `C` `N` `B` `Shift+B`.
- **Find** (Filters tab): preset lists to select from (a click selects and flies there), such as the most
  massive galaxies, richest clusters, Milky Way analogues, close pairs,
  mergers, starbursts, quenched centrals, biggest black holes and
  feedback-free starbursts.
- Documentation: an HD Mode guide (User Guide → HD Mode), and a table of
  every HD component with the SAGE26 fields that build it (Physics
  Reference → HD Galaxy Components).

### Changed

- **One selection marker.** A cyan ring sits on the selected galaxy, with
  smaller rings on its group. The rings stay the same size on screen, and
  rings that would pile up merge.
- The **Target** and **Environment** tabs are gone:
  - selection is by double-click, the card, Find or the Console;
  - the environment filter (now with Pairs) is at the end of the
    Structure tab.

  The tabs are laid out in two rows, with Box before Record.
- The card's Approx Age says "Needs full SFH" when the catalogue has no
  star-formation histories (SAGE `SaveFullSFH 0`).

### Removed

- The Highlight Galaxy / Highlight Members buttons and the separate Galaxy
  / Group Info cards, replaced by the selection rings and card.

### Notes

- HD needs a GPU. On software OpenGL (llvmpipe, Apple Software Renderer,
  Remote Desktop, a VM without drivers) the HD buttons are greyed out and
  say why;
  `VISAGE_HD=1` turns HD on anyway.

## [2.7.4] — 2026-10-19

### Changed

- **Crisper galaxies.** With glow on, each galaxy is now drawn as a
  flat-topped disc with a soft edge on a faint glow, instead of a
  gaussian that fades from the centre. Galaxies have a defined edge at the
  same brightness, and members of groups and clusters stay easier to tell
  apart. With glow off, galaxies render as before.

## [2.7.3] — 2026-10-19

### Changed

- **Smoother view: up to 60 fps.** Frames are now JPEG-encoded with Pillow
  (libjpeg-turbo) instead of VTK's built-in encoder: the same quality-100
  image in ~3 ms instead of ~35 ms. Each frame sent is the one just drawn,
  so the view no longer lags a frame behind the mouse. The fly-through,
  auto-rotate, orbits and Story Mode run at up to 60 fps and are paced by
  the clock, so on a slower machine a move keeps its speed with fewer
  frames. Mouse dragging can reach 60 fps, and a held-still mouse sends
  nothing. Pillow is now a listed dependency (it was already installed
  with matplotlib).
- **Large models stay smooth.** On big boxes such as microUchuu, frames
  (up to ~1 MB each) were drawn faster than the websocket could send them.
  They queued up and reached the browser late and in bursts (4–16 fps
  received while 40 were sent). At most two frames are now in flight.
  Background snapshot preloading also pauses while the view is moving, and
  carries on as soon as it stops (or at once when playback needs it).
- **Galaxies in groups and clusters stay distinct.** Each galaxy's glow is
  now a bright core half the old width on a faint wide glow, and galaxies
  in crowded regions are dimmed by how many glows pile up on them. On large
  boxes, cluster cores used to merge into flat white blobs. Isolated
  galaxies keep their brightness. The crowding is worked out by the
  background loader with each snapshot, so changing snapshot costs nothing
  extra. With glow off, galaxies render as before.
- `--perf` now waits for the GPU before timing `render`, and adds
  `between` (the rest of each frame's time: input, sending, waiting) and,
  when frames are drawn that nobody sees, `renders/frame`.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- Closing a browser tab while the view was moving no longer prints a
  `ConnectionResetError` traceback.

## [2.7.2] — 2026-10-18

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **SAGE26 runs made with MPI now load every galaxy.** An MPI run writes one
  file per rank (`model_0.hdf5` … `model_<N-1>.hdf5`), and ViSAGE read only
  `model_0`. A 4-rank run therefore showed about a quarter of its galaxies,
  a thinned-out box. All rank files are now read as one catalogue, for the
  view, filters, colour-by ranges, galaxy info and catalogue export. The
  rank count comes from the run's own header, so rank files left over from
  an earlier run in the same folder are ignored. A missing rank file is
  reported by name.
- **Command-line options now last the whole session.** Opening a model from
  the Launch wizard, or switching to a recent model, restarts ViSAGE. The
  restart used to drop `--perf`, `--gpu`, `--n-jobs`, `--cache-gb` and the
  mass cuts. It now passes them on.

## [2.7.1] — 2026-10-18

### Added

- **`--perf`** (or `VISAGE_PERF=1`) prints frame-delivery timing every few
  seconds while the view is moving: fps, frame size, render time, total
  render + readback + JPEG time, and bytes per frame. It shows which step
  is slow on a given machine.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **Sluggish view on Windows.** Windows wakes sleeping threads on a
  ~15.6 ms tick, so every short wait in the frame scheduler and playback
  loops was rounded up to a whole tick. Windows 11 also throttles processes
  with no foreground window (ViSAGE's console, while you use the browser).
  ViSAGE now requests 1 ms timer resolution and opts out of power throttling
  for its own process.
- **PSO gallery labels use forward slashes on Windows**, matching macOS and
  Linux.

## [2.7.0] — 2026-10-18

### Added

- **Windows support.** The viewer runs natively on Windows: Explore,
  Lightcone and Story Mode, recording, and the Console (PowerShell in a real
  terminal).
- **SAGE26, SAGEswarm and LightSAGE on Windows.** Their C/C++ builds and bash
  scripts can't use Windows compilers, so on Windows the Launch Mode flows
  run every clone, build and run step inside WSL automatically. Checkouts
  stay on the Windows drive and paths are translated both ways, so the
  native viewer opens the results directly. A new **Install Linux build
  tools** step installs the compilers and libraries inside WSL in one click.
  If WSL is missing, the wizard explains how to install it.
- **Hardware detection.** At startup ViSAGE reports the OS, the CPUs it will
  use, RAM and cache budget, and the GPU that is actually rendering. It warns
  when OpenGL has fallen back to the CPU (Remote Desktop, a VM, a missing
  driver).
- **`--gpu auto|high|low|system`** (or `VISAGE_GPU`). On a Windows laptop with
  integrated and discrete graphics, `auto` sets the Windows "High
  performance" graphics preference for Python so the discrete GPU renders.
  `high` also requests the discrete GPU on Linux (NVIDIA PRIME, DRI_PRIME,
  WSLg).
- **SAGE26 compiles on every core** (`make -j`), builds serially when no MPI
  compiler is installed, and finds Debian/Ubuntu's HDF5.
- CI now runs the test suite on Linux, macOS and Windows.

### Changed

- Worker threads and the snapshot cache now follow what this process may
  actually use: a cluster job's CPU allocation and memory limit, not the
  whole node.
- On Windows and on Linux machines with no display, VTK renders off-screen,
  so no stray native window appears. macOS and Linux desktops are unchanged.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **Wizard commands failed on Windows.** The terminal and Cancel button
  relied on Unix-only system calls.
- **Scripts the wizard saved on Windows had Windows line endings**, which bash
  rejects (`$'\r': command not found`). `.par` files, `run_pso.sh`,
  `run_lightcone.sh` and the build helpers are now always written with Unix
  line endings.
- **Switching models on Windows broke for paths with spaces.** The relaunch
  now quotes its arguments.
- **The cache budget ignored the machine's RAM on Windows**, always assuming
  8 GB.
- **MOV recording on Windows** uses a bundled ffmpeg when none is on `PATH`.

## [2.6.4] — 2026-10-01

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **Massive, quenched galaxies no longer render blue in Structure mode.** The
  bulge used `RdBu`, whose top end is blue, so a high bulge-to-total galaxy
  had a blue core. It is now amber.
- **More gas means more light.** The hot, CGM and cold-gas layers used
  matplotlib's light-to-dark sequential maps, so under emissive (additive)
  rendering the most massive hot atmospheres came out near-black. Each
  component now keeps one hue (red hot, green CGM, blue cold) and its mass
  sets brightness and size.
- **Hot atmospheres are no longer capped at 3e11 Msun.** The hot-gas range now
  runs to 1e14, so group and cluster atmospheres are distinguished, and the
  CGM and hot shells are weighted the same as the cold-gas layer.
- **Galaxy and Group Information cards no longer lose their last rows.** They
  grew past the bottom of the render area and were clipped (hiding Environment
  and Approx Age). They now stop at the bottom of the view and scroll.

## [2.6.3] — 2026-09-21

### Changed

- **The FOF central is green, not gold.** Against the members' blue and red
  and the galaxies' own warm splats, gold was the one marker that
  disappeared. It is also drawn larger than a member, so a member in front of
  it still leaves a rim showing.
- **Highlight Members markers have shape.** The member, central and selected
  markers are lit spheres with a specular highlight rather than flat discs.
- **Isolate's stars are a backdrop.** They were scattered in a shell around
  the isolated object, which put half of them between the viewer and it,
  reading as specks over the galaxies. They are now anchored to the camera at
  a distance that tracks what is being looked at, so they always sit beyond
  the scene, and they are repositioned as the camera moves. The count is
  90,000 because a full sphere around the camera only shows about 3-4% of
  itself at any moment — roughly 3,000 on screen, matching the old density.

  Emissive galaxies add light rather than blocking it, so a star behind one
  still shines through the glow. The field therefore fades out as it
  approaches the object's direction (smoothstep, full sky from about 2.2x its
  angular radius outward) instead of being cut away, which would leave a
  hard-edged hole.
- Galaxy glow eased from 1.8 to 1.7.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- A spurious `divide by zero encountered in matmul` warning from Apple's
  Accelerate BLAS, fired on every camera move while isolating.

## [2.6.2] — 2026-09-21

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **Halo opacity jumped whenever the view narrowed.** The crowding scale that
  fades a dense box was measured on the haloes left after masking rather than
  on the snapshot, so a focus, isolate or filter took microUchuu from 386,585
  haloes to a handful and the alpha jumped 0.02 to 0.05 — the flythrough
  visibly changed the moment it stopped on a group. Crowding is a property of
  the box and is now measured on the whole snapshot, so the scaffold holds the
  same alpha through free flight, focus and back.
- **Isolate now reports itself as focused.** It always applied a focus mask —
  which is what makes the galaxies draw their disk and bulge layers — but left
  the Focus button reading "off", so the button and the view disagreed and the
  first press of Focus appeared to do nothing.
- **Photometry is no longer emissive.** The synthetic-photometry stack
  inherited the galaxies' emissive splats, but its composite is already a
  calibrated brightness (median-balanced flux, asinh stretch) carried in
  per-point alpha; adding it instead of blending it discarded that
  calibration. It renders alpha-blended as before.

## [2.6.1] — 2026-09-19

### Changed

- Galaxy glow eased from 2.0 to 1.8 — at 2.0 the galaxies read a little too
  much like stars.

## [2.6.0] — 2026-09-19

### Changed

- **Galaxies glow.** The galaxy splats are emissive, so overlapping galaxies
  add light like real emitters instead of alpha-blending toward grey; bright
  cores build up and the field gains dynamic range. Brightness is shaped by an
  asinh curve on the scalar before the colormap lookup, the same stretch the
  photometry stack uses, so faint galaxies lift and bright ones compress.
  Fixed at strength 2.0.

  Emissive is a property of the point-gaussian mapper, so it applies to the
  galaxy actors alone: the haloes stay alpha-blended and their render is
  unchanged, verified pixel for pixel. There is no renderer-wide tone-mapping
  pass — that would have lifted the haloes too.

  One consequence of the mode: VTK scales an emissive splat by its actor's
  opacity before adding it, so a layer at 0.15-0.5 alpha would clamp to almost
  nothing. Emissive layers therefore render at full actor alpha with their
  per-layer weighting carried in the colours instead.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **A galaxy with both CGM and hot gas now shows both.** The halo-gas shells
  were chosen by the `Regime` flag — CGM *or* hot, never both — so a galaxy
  carrying both components only ever showed one, and a model with no `Regime`
  field rendered every galaxy as hot. The two are now independent shells over
  the cold-gas base, each drawn for the galaxies whose mass in that component
  is non-zero: CGM at 0.85x the envelope radius, hot at 1.0x. Galaxies with
  neither keep just the cold-gas base instead of a zero-mass shell.

## [2.5.2] — 2026-09-19

### Changed

- **Screenshots are supersampled.** Stills are now rendered at twice the
  window size and downsampled, instead of being rendered at native size and
  upscaled (`vtkWindowToImageFilter`'s own scaling renders in tiles and leaves
  seams, and upscaling adds no detail). Splat edges and labels in a saved
  figure come out visibly cleaner; the interactive view is untouched and the
  render window is restored immediately after the capture.
- **The background is a very dark blue-black gradient** rather than flat
  black, so the box sits in something instead of floating in a void. Subtle
  enough not to tint the data.

## [2.5.1] — 2026-09-19

### Changed

- **Halo opacity now fades with how crowded the box is.** A box with hundreds
  of thousands of haloes stacks overlapping splats into a solid wash at the
  opacity a sparse box needs, so the layer scales its alpha by halo count:
  full 0.05 at or below 150,000 haloes (Millennium, The300), tapering to a
  floor of 0.02 for microUchuu-sized boxes (~390,000) and larger. The setting
  itself is unchanged — console commands and box profiles still address 0.05
  — and the scaling survives an in-place opacity change.

## [2.5.0] — 2026-09-19

### Added

- **Isolate button in the navigation panel.** A magnifier beside Focus and
  Centre hides every halo and galaxy except the selected one and frames the
  camera on what survives. Selecting a halo keeps the galaxies of the FOF
  group living in it, so an isolated group is actually populated; selecting a
  galaxy keeps that galaxy. A field of coloured stars (spectral-class palette,
  fixed pixel size) is drawn around the isolated object and disappears the
  moment Isolate is dropped — by the button itself, by Focus, Centre, Reset
  Camera, or any Go. Pressing the button again restores the full scene.
- **Galaxy properties are discovered from the model file.** Every per-galaxy
  dataset ViSAGE has no named field for is now read automatically into
  `GalaxySnapshot.extra`, described from the file (readable label, log or
  linear scale, range from the data percentiles), and given both a filter
  slider and a Colour-by entry. Fields are split by what they describe, so a
  host-halo property lands among the halo sliders and a galaxy property among
  the galaxy ones. Bookkeeping datasets (`DT`, `MergeIntoID`,
  `MergeIntoSnapNum`, `MergeType`, `QuasarModeBHaccretionMass`,
  `SAGEHaloIndex`, `SAGETreeIndex`, `SimulationHaloIndex`, `SnapNum`) are
  excluded, matched case- and underscore-insensitively.
- **Update checks for SAGE26, SAGEswarm and LightSAGE.** Each wizard menu
  fetches and reports where its checkout stands against the remote — up to
  date, N commits behind, local commits ahead, no upstream, or unreachable —
  and offers an Update entry (`git pull --ff-only --recurse-submodules`) when
  there is something to pull. Non-git directories are reported as such.
- **Memory-budgeted snapshot cache.** Snapshots are cached against a byte
  budget (half of physical RAM by default; `--cache-gb` or `$VISAGE_CACHE_GB`)
  instead of a snapshot count, evicting least-recently-used snapshots and
  their KDTrees. Completed prefetch Futures are released so they no longer pin
  every snapshot in memory.

### Changed

- **The halo cap is gone.** `max_halos` now defaults to no limit, so every
  halo above the mass floor is loaded instead of a random 100,000 sample —
  microUchuu goes from 100,000 to 386,585 haloes at z = 0. `--max-halos N`
  still applies a ceiling if one is wanted. Nothing else in the pipeline
  thins the data.
- **Opacity sliders removed.** Haloes render at a fixed 0.05 and galaxies at
  full opacity; the halo layer's per-layer opacity floors are gone, so the
  setting is honoured exactly. Console commands and saved box profiles can
  still drive opacity.
- **SAGE26 has its own launch-mode menu**, beside SAGEswarm and LightSAGE, in
  place of the old "Run SAGE26" entry and the "Start Fresh" submenu: run the
  local checkout, compile it, update it, or (re-)clone it.
- **Filters and Colour-by are alphabetical** in both the halo and galaxy
  sections.
- Environment tab's "Clear" button is now "Clear Indicator", matching Target.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **Haloes were missing for runs configured with consistent-trees ASCII.**
  TreeName points at the ASCII file itself, which matches none of the
  `TreeName.n` patterns, so the tree search came back empty and only the
  galaxies rendered. Tree resolution now also accepts a TreeName that is a
  complete file name, and falls back to a converted lhalo_binary set found in
  the tree directory or one of its subdirectories (validated by header sniff).
  When nothing readable is found the message says so, and says that ASCII
  trees need converting.
- **Re-cloning a repository failed** with "check internet connection": git
  refuses to clone onto an existing directory. An existing checkout is now
  moved aside to `<name>.backup-<timestamp>` — never deleted, since it may
  hold edited configs or output — before cloning.
- **Stellar Age was greyed out** when SAGE spelled its SFH datasets
  differently. The pair is now matched by shape and pattern rather than the
  exact names `SFHMassDisk` / `SFHMassBulge`.
- **Four halo filter sliders did nothing.** Vmax now filters the haloes (and
  counts towards the "any filter active" check); Len, Concentration and Spin
  filter the galaxies by their host-halo columns, which is where that data
  lives, and have moved to the galaxy section accordingly.

### Performance

- **Colour mapping is vectorised.** Handing VTK scalars plus a colormap made
  PyVista convert values to colours one point at a time in Python — about
  400 ms per actor for 200,000 points, on every redraw. Layers now pass
  finished RGBA built from a 256-entry lookup table: a 386,585-object redraw
  drops from seconds to ~21 ms (galaxies) and ~23 ms (haloes), with colours
  identical to VTK's own lookup table.
- **Opacity changes no longer rebuild the scene** — they set actor properties
  in place (243 ms → 0.01 ms for 60,000 galaxies).
- **Filter sliders are debounced** (120 ms trailing), so dragging a thumb no
  longer recomputes masks and rebuilds point clouds on every intermediate
  value.
- **FXAA anti-aliasing** is enabled on the plotter.

## [2.4.0] — 2026-09-19

### Added

- **Isolate button (magnifier) in the navigation panel.** A third small button
  beside Focus and Centre hides every halo and galaxy except the selected one.
  Selecting a halo keeps the halo together with the galaxies of the FOF group
  living in it (the nearest galaxy within 1.5 Rvir and its members); selecting
  a galaxy keeps that galaxy alone. The camera is framed on whatever survives —
  the bounding radius of the kept objects, floored at the halo Rvir — so the
  isolated group is in view rather than off-screen. Pressing the button again
  restores the full scene. Reset Camera keeps filling the remaining width of
  the row.

## [2.3.2] — 2026-09-01

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **FITS catalogue export failed on the units note.** The exported metadata
  carries a note that contained an em dash, and FITS headers only accept
  printable ASCII, so every FITS export aborted with `FITS header values must
  contain standard printable ASCII characters`. Header keywords, header values
  and column units are now coerced to ASCII on the way out: common Unicode
  punctuation is mapped to its ASCII equivalent (dashes, quotes, `°`, `µ`,
  `×`), accents are stripped, and anything left outside printable ASCII
  becomes `?`. This also covers non-ASCII coming in from output paths and
  `.par` file entries. CSV, TXT and HDF5 exports are unchanged.

## [2.3.0] — 2026-08-13

### Added

- **HDF5 merger trees (`TreeType lhalo_hdf5`) are now read.** Boxes whose trees
  are HDF5 — The300 among them — previously showed no haloes at all, because
  the reader only understood the packed lhalo_binary struct and silently
  parsed the HDF5 header bytes as halo counts. The format is now detected from
  the file itself (no new configuration), and `TreeName.N.hdf5` is found as
  well as a bare `TreeName.N`. Field names are resolved by alias, since these
  files use the Illustris/LHaloTree spelling rather than the struct's:
  `SubhaloPos`, `SubhaloVMax`, `FirstHaloInFOFGroup`, and — for the mass —
  whichever `Group_M_*` column is populated (see below). Positions stored in
  kpc/h are converted to Mpc/h, detected by comparing against `BoxSize`.
  Verified against SAGE's own output for The300 at z=0: 79,890 host haloes,
  matching its `Type == 0` count exactly, with identical masses and positions.
- **A tree file that can't be found now says so**, instead of reporting
  `none found above mass cut` as though the mass floor had filtered
  everything out.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **Haloes came back empty on tree files that don't carry the mass in `Mvir`.**
  Tree sets disagree on which column holds the halo mass, so ViSAGE now tries
  several and takes the first that is actually populated — `Mvir`, `M_TopHat`,
  `M_Mean200` for lhalo_binary; those plus `Group_M_Crit200` /
  `Group_M_TopHat200` / `Group_M_Mean200` and other common spellings for
  lhalo_hdf5 (SAGE itself maps `Group_M_Crit200` onto `Mvir`). Columns that
  are present but all zero are skipped. Preference order is strict, so trees
  that do populate `Mvir` are read exactly as before, and `Rvir`/`Vvir`, the
  mass cut, colouring and filtering all follow the chosen column. The load
  line names the column when it isn't `Mvir`.
- **Only FOF centrals are rendered as host haloes on HDF5 trees.** Their mass
  columns are populated for satellites too, so — unlike lhalo_binary, where
  satellites carry `Mvir = 0` and the mass floor excludes them — centrals are
  now selected explicitly via `FirstHaloInFOFGroup`.

### Performance

- **HDF5 tree files are scanned once, not once per snapshot.** h5py serialises
  the per-tree reads and parallelising doesn't help (threads gained nothing,
  processes were ~4× slower), so a naive per-snapshot read of The300's 152k
  trees would have cost ~65 s × 129 snapshots. Each file is now indexed once
  into memory (~40 s for 5.5M host haloes across 118 snapshots) and every
  snapshot is served from that index in milliseconds, so preloading the whole
  run costs no further I/O. The build is locked per file, so the snapshot
  loader's threads share one scan rather than duplicating it.

## [2.2.2] — 2026-08-13

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **Haloes came back empty on tree files that don't carry the mass in `Mvir`.**
  The lhalo_binary struct has three mass columns (`Mvir`, `M_TopHat`,
  `M_Mean200`) and tree sets from different simulations / converters populate
  different ones; ViSAGE only ever read `Mvir`, so trees that leave it at zero
  rendered no haloes at all (`Haloes: none found above mass cut`). The reader
  now takes the mass from the first of those columns that is actually
  populated, per tree file and snapshot, and says which one it used when it
  isn't `Mvir`. Preference order is strict, so trees that do populate `Mvir`
  are read exactly as before — and Rvir/Vvir, the mass cut, colouring and
  filtering all follow the chosen column.

## [2.2.1] — 2026-07-30

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **SED synthesis failed on lightcones whose scale-factor list is a relative
  path** (e.g. microUchuu's `input/microuchuu/trees/Uchuu100_scalefactor.txt`).
  The stage read `FileWithSnapList` from the lightcone header, which SAGE
  stores relative to its *own* run directory — so it didn't resolve from where
  the SED step runs and the pipeline aborted with a `FileNotFoundError`. The
  run script now passes the absolute `ALIST_FILE` to the SED stage via a new
  `--alist` flag; relative header paths are also resolved against the lightcone
  file's own directory as a fallback, and the error message now says to pass
  `--alist`. Existing cached `run_lightcone.sh` scripts are auto-upgraded on
  load to include the flag (band and dust/metallicity choices preserved).

## [2.2.0] — 2026-07-30

### Added

- **Synthetic Photometry (SED) is now a false-colour image builder on its
  own layer.** In Lightcone Mode the **Box** tab is replaced by a
  **Photometry** tab driving a completely separate galaxy-splat layer with
  its own **Visible** / **Opacity** — so photometry can be shown with the
  galaxies on, off, or on its own (turn the galaxies off and view the
  photometry alone). It's hidden by default. When shown it paints a **stack**
  of the ticked filters into a proper astronomical false-colour composite
  (à la Lupton et al. 2004): each filter is tinted a representative colour
  (u/UV → violet, g → green, r/i/z & JHK/WISE → deepening reds, …), and the
  per-galaxy channel *ratios* carry the real SED shape (median-balanced,
  contrast-boosted) so galaxies come out visibly blue / red / yellow by their
  actual colours, with an asinh brightness stretch — rather than washing to
  a flat white. It's a mock multi-band image, drawn as nested gaussian shells
  (a small near-opaque core inside fainter haloes) so the splats read as
  crisp, defined points. Each splat's alpha is its own brightness, so faint
  galaxies are transparent rather than opaque dark disks — no dark spots
  where a dim foreground galaxy overlaps brighter ones behind it.
  Filters are multi-select (ticks show the stack) and mass-to-light (`M*/L`)
  entries stack alongside them; a colour-swatch legend shows the active
  stack. Switching photometry on hides the normal galaxies by default (and
  switching it off brings them back) so the image reads cleanly; re-enable
  the galaxies to overlay both.
- **Load Existing Lightcone.** The LightSAGE wizard's scan step offers a
  **Load Existing Lightcone** button that lists any `cli_lightcone` `.h5`
  files already in `sage_outputs/lightcone/` (or the legacy
  `~/.visage/lightcone_output/`, or recent session models) and opens the
  chosen one straight into Lightcone Mode — no clone/build/run needed.
- **SED synthesis: metallicity + dust options.** The LightSAGE run-script
  SED stage gains checkboxes: **metallicity** (on by default — uses each
  galaxy's own mass-weighted stellar Z = `MetalsStellarMass/StellarMass`,
  binned; uncheck to force solar for everyone), **dust** (off by default — a
  Calzetti starburst attenuation of configurable V-band optical depth
  `SED_DUST2`, which reddens the galaxies), and **dust emission** (off; when
  dust is on, re-emits the absorbed energy in the IR via Draine & Li 2007, so
  the mid-IR WISE bands become physical rather than caveated). All are also
  exposed on the `visage-sed` CLI (`--no-metallicity`, `--dust`, `--dust2`,
  `--dust-emission`).
- **Catalogue export supports lightcones.** Export now reads a flat
  `cli_lightcone` file directly (no `Snap_N` group) — so its columns,
  including any synthetic-photometry `mag_rest_*` / `mag_obs_*` datasets,
  come through — and a **Whole Lightcone** scope (the default in Lightcone
  Mode) exports every galaxy in the cone.

### Changed

- **Lightcone camera framing.** Reset / default view now zooms in on the
  cone (filling the viewport width rather than fitting the bounding sphere
  to the shorter axis, which left it a tiny sliver), kept horizontal and
  centred end to end. The **go-to-centre** button in Lightcone Mode now
  stands at the observer (coordinate origin) looking outward along the
  cone, sky spread horizontally, instead of using box-centre math.
- **Colourbar limit labels lightened** in the Structure panel (`#6b7280` →
  `#a3adbb`) so the min/max values are legible.
- **Lightcone flythrough — gentler first zoom.** The first move (from the
  whole-cone framing into the nearest group) is now distance-scaled to fly
  at the same linear speed as Box Mode's approach, instead of swooping the
  much larger distance in the same fixed time.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **Lightcone galaxies popped in and out when rotating/panning from the
  observer view.** The go-to-observer camera parked its focal point ~1 Mpc
  from the eye, so VTK's clipping-range heuristic (which scales with the
  focal distance) collapsed the near plane and clipped the deep cone as the
  camera moved. The focal point now sits at the cone centre, so the whole
  cone stays rendered while you orbit or pan.
- **Photometry is fully decoupled from the Galaxies section.** It's now its
  own layer with its own controls, so nothing about it touches (or is touched
  by) the galaxy colour-by / colormap.
- **`./bin/visage` could silently run a pip-installed copy instead of the
  checkout.** The launcher used `python -m visage.cli`, which resolves
  `visage` against the current directory — so launching from anywhere other
  than the repo root picked up an installed `sage-viewer` in site-packages,
  making local code edits appear to do nothing. It now prepends the repo
  root to `PYTHONPATH` (so the checkout always wins) and prints a one-line
  banner showing which `visage` file and version is actually running.

## [2.1.3] — 2026-07-29

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **Session Models could show entries pointing at files that no longer
  exist**, with no way to tell why or where they came from — every launch
  ever recorded a path into `~/.visage/session_models.json` and nothing
  ever pruned it. Loading the registry now drops any entry whose file is
  gone (and persists that cleanup); the dropdown also shows each entry's
  containing folder as its subtitle (full path on hover), so two entries
  with the same name/kind — e.g. two lightcones — are distinguishable.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **SED Structure-panel section was showing colour indices/mass-to-light as
  dropdown options that silently did nothing, and the "Colour by band"
  picker displayed the general dropdown's current mode (e.g. "structure")
  as if it were selected.** Both were wiring bugs from the previous
  release: the colour-index/mass-to-light list-building helper was written
  but never actually called, and the picker shared its `v_model` with the
  general "Colour by" dropdown instead of its own dedicated state. The
  picker now has its own state (clearing back to a placeholder whenever a
  non-SED mode is active elsewhere), and colour-index/M\*/L modes get their
  intended default colormap (diverging `coolwarm` / mass-like `cividis`)
  and computed colorbar range, not the generic fallback.

- **A `run_lightcone.sh` saved by an older ViSAGE version never gained new
  wizard features.** Since a saved script was loaded verbatim, one saved
  before the per-band checkbox refactor kept its old single `SED_BANDS`
  text field forever — the new 14-checkbox grid simply never appeared,
  even after upgrading ViSAGE. Loading a script now detects an outdated
  structure and regenerates it from the current template, carrying every
  customizable value forward (paths, ra/dec/z, SED settings) and mapping
  the old space-separated band list onto the matching new checkboxes.

### Changed

- **All 14 SED filter-band checkboxes are checked by default** in the
  LightSAGE run script (previously WISE W1-4 defaulted off); uncheck any
  you don't want. `visage.sed.filters.DEFAULT_BANDS` (used by the
  standalone `visage-sed` CLI) matches. WISE's mid-IR flux is still
  dominated by dust emission this pipeline doesn't model — that caveat
  applies regardless of the checkbox default.

## [2.1.1] — 2026-07-29

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- **Stale `LIGHTCONE_DIR` in a saved `run_lightcone.sh`.** A previously-saved
  run script could reference a LightSAGE checkout that no longer exists —
  moved, deleted, or cloned under an older ViSAGE version's folder-naming
  convention (`sage-lightcone` vs `LightSAGE`) — failing stage 1 outright
  with "No such file or directory". `LIGHTCONE_DIR` is now always resynced
  to whatever the current session's scan actually found and verified when
  loading a saved script, while every genuine user preference in it (ra/dec/z
  ranges, output dir, SED settings) is left untouched.

## [2.1.0] — 2026-07-29

### Added

- **LightSAGE lightcone extraction flow in the Launch wizard.** A third guided
  flow, alongside SAGE26 setup and SAGEswarm: clone LightSAGE (upstream repo
  `sage-home/sage-lightcone`) → build *only* the `sage2kdtree` / `cli_lightcone`
  tools (SAGE itself is never rebuilt — ViSAGE feeds in your existing SAGE26
  output) → configure the two-stage pipeline → run it, streamed to the wizard
  terminal → **Visualize lightcone** launches straight into Lightcone Mode on
  the result. The macOS build step auto-detects an Apple-clang/SDK mismatch
  (Xcode's newest SDK ships libc++ headers newer LLVMs don't support) and
  falls back to a compatible installed SDK. All generated build/run scripts
  live under `~/.visage/`, never inside the third-party checkout. Reachable
  from the wizard menu ("LightSAGE") and a new toolbar button beside the
  SAGEswarm one. The produced lightcone is written to `<cwd>/sage_outputs/
  lightcone/` — ViSAGE's standard output folder, alongside screenshots,
  recordings, and exported catalogues.

- **Synthetic photometry (SED) for LightSAGE lightcones.** An optional third
  pipeline stage forward-models broadband AB magnitudes for every lightcone
  galaxy from its star-formation history, using
  [python-fsps](https://github.com/dfm/python-fsps) (`pip install
  "sage-viewer[sed]"`). Enabled via **SED_ENABLED** in the LightSAGE
  run-script parameter form, with a **SED_FRAME** choice (rest / observed /
  both) and a 14-checkbox, 2-column grid of individual filter bands (GALEX
  FUV/NUV, SDSS ugriz, 2MASS JHKs, WISE W1-4 — UV/optical/NIR checked by
  default, WISE off by default since its mid-IR flux needs a dust model this
  pipeline doesn't have). Computes rest-frame (10 pc), observed-frame
  (luminosity-distance, K-corrected), or both, using the simulation's own
  cosmology rather than an assumed one. Results are written back into the
  lightcone HDF5 file as `mag_rest_<band>` / `mag_obs_<band>` datasets. When
  present, a new **Synthetic Photometry (SED)** section appears in the
  Structure panel (LightSAGE mode only) with a dedicated colour-by-band
  dropdown — every raw band, every derived colour index (e.g. g-r) between
  adjacent/broadest bands in a frame, and mass-to-light ratio for bands with
  a known solar magnitude — via the same colormap mechanism as every other
  property, with mode-appropriate default colormaps (diverging for colour
  indices, frame-distinct sequential for raw bands).
- **Wizard checkbox parameters render in a 2-column grid.** Any
  `*_ENABLED`-suffixed parameter-form field is now laid out half-width so
  consecutive checkboxes (like the new SED band picks) wrap into two columns
  instead of one long vertical list; text fields are unaffected (still
  full-width, one per row).

- **Lightcone Mode — the full Explore UI on a lightcone.** `visage --lightcone
  FILE` opens a `cli_lightcone` HDF5 output in the exact same toolbar,
  navigation panel, and info panel as a SAGE box — same gaussian-splat
  rendering, colour-by modes, and colormaps. Reads every SAGE field carried in
  the flat lightcone file into a full galaxy snapshot plus host haloes built
  from the `Type == 0` centrals. The snapshot slider becomes a redshift/time
  cut spanning only the snapshots present in the cone: moving it removes the
  near (lower-redshift) side, keeping the far side, with the full cone shown
  at the slider's maximum. Camera reset frames the cone horizontally, centred
  in the viewport.

- **Wizard parameter form.** Every editable config the wizard opens (SAGE26
  `.par`, SAGEswarm `run_pso.sh`, LightSAGE `run_lightcone.sh`) is now shown as
  a list of labelled boxes — one per option, pre-filled with its current value
  — instead of a raw text editor. Edits fold back into the file on Save & Run,
  preserving comments, quoting, and layout.

- **Session models.** The Launch-Mode dropdown now lists every box and
  lightcone opened so far in the session under **Session Models**, and
  clicking one jumps straight back to it. Persisted across relaunches in
  `~/.visage/session_models.json`, so switching from a lightcone to a box (or
  back) never loses track of what was open.

### Changed

- **No galaxy display cap.** Every galaxy passing the mass floor now loads —
  there's no benefit to downsampling since all snapshots are preloaded up
  front. `--max-galaxies` is removed from the CLI.

- **Flythrough tours groups and clusters continuously.** In both Explore and
  Lightcone Mode, flythrough no longer ends by zooming out to orbit the whole
  box/cone forever — it now keeps moving from one group/cluster to the next
  indefinitely. Reset Camera in Lightcone Mode now correctly reframes the
  cone (`Scene.is_lightcone`-aware) instead of using box-at-the-origin math.

- **Launch-wizard menu cleanup.** The hamburger dropdown's "EXPLORE MODE"
  heading is removed (the menu now serves both Explore and Lightcone Mode).
  "Start Fresh" moved to the end of the setup-choice list, and both
  "Switch to SAGE26 setup" buttons (in the SAGEswarm and LightSAGE flows) are
  now labelled "Back".

### Removed

- **FoF (friends-of-friends) satellite→central link lines.** The gold link
  overlay, its toggle button, and the underlying `fof_segments` data have been
  removed entirely. The separate FOF-*group* inspection features (Group Info
  panel, Highlight Members, environment classification) are unaffected.

---

## [2.0.0] — 2026-07-24

### Added

- **SAGEswarm calibration flow in the Launch wizard.** A new guided flow mirrors
  the SAGE26 setup path — clone SAGEswarm → `pip install -r requirements.txt` →
  pick the compiled `./sage` binary + `.par` → set constraints (`-x`) + output
  dir (`-o`) → run `python main.py …`, streamed to the wizard terminal. Reachable
  from the wizard menu ("SAGEswarm") and from a new toolbar button beside the
  Launch Mode button. The header step chips are now flow-aware (`wiz_steps`
  state var).
- **Live PSO plot gallery.** While a SAGEswarm run is in progress, ViSAGE watches
  the SAGEswarm main folder (the run's cwd) for `*.png` diagnostics and shows
  them in a dedicated, right-docked gallery panel that refreshes as plots appear
  or change (mtime-diffed, base64-inlined; server-side timer, no client polling).

### Changed

- **Rebrand: SAGE-Viewer is now ViSAGE.** The import package `sage_viewer`
  is renamed to `visage` and the CLI command `sage-viewer` becomes `visage`.
  GitHub URLs point to `MBradley1985/ViSAGE`. The PyPI distribution stays
  **`sage-viewer`** (`pip install sage-viewer`) — `visage`/`vi-sage` are blocked
  on PyPI by the existing `visage` project. This is a breaking change for anyone
  importing `sage_viewer` or invoking the old `sage-viewer` command.

- **Galaxy splats scale with the subhalo virial radius.** All galaxy layers
  (CGM/Hot outer envelope, cold-gas envelope, focus-only disk/bulge, and the
  Colour-by halo) are now sized by the galaxy's `Rvir` (read from the SAGE
  output; analytic Δ=200 fallback from Mvir where missing) instead of a fixed
  stellar-mass mapping. Most galaxies render tighter and less diffuse, while
  massive cluster centrals gain their true extent.

---

## [1.3.0] — 2026-07-17

### Added

#### Story Mode — presentation playback over the live 3D view

A new **Story Mode** button (next to Fly-through) opens a dropdown of
*stories* — JSON files defining an ordered set of *scenes*, each a fully
captured viewer state (snapshot, camera, layer/filter/environment state,
focus) plus overlays and an optional camera motion — played back like slides
with Previous / Play / Pause / Next in a bottom HUD.

- **Discovery.** Stories load from `sage_stories/` in the launch directory
  (user stories, local-only) plus the examples bundled with the package
  (`sage_viewer/examples/`); a local story overrides a bundled one with the
  same title. Two examples ship: **Example Tour** (minimal) and
  **Presentation Template** (a full talk skeleton to copy and fill in).
- **Portable scenes.** Snapshots may be symbolic — `"first"`, `"last"`,
  `"40%"`, or a redshift like `"z=1.5"` — resolved against whatever model is
  loaded, and `camera: "box"` frames the box regardless of box size, so
  stories carry across outputs.
- **Motion.** Scenes can be `still`, `orbit`, `snapshot_sweep` (animate
  through cosmic time, with optional looping and pre-rendering during story
  load for instant playback), or `flythrough` (tour the massive structures;
  optional `rewind_to` plays a cached snapshot rewind back to a target
  redshift; `targets` can select galaxies instead of haloes; `style:
  "normal"` gives the calmer toolbar-style tour).
- **Overlays.** Titles, headings, body text, citations, LaTeX equations
  (vendored KaTeX under `static/katex/` — no network needed), images, videos,
  audio, and a clickable `scene_menu` grid of every scene. Overlays are
  authored on a fixed virtual stage that scales uniformly to fit any window,
  and media is served from `sage_viewer/static/` at `/sage_static/`.
- **Playback behaviour.** Story-level `autoplay` starts playback on entry;
  per-scene `hold` waits for Next instead of auto-advancing; scene changes
  are smoothed with a freeze-frame crossfade; per-scene `theme` and
  `chrome.hide_panel` give full-bleed presentation chrome. Scenes can declare
  a `models` layout (`primary` + `adjacent`); the pre-story layout, camera,
  state, and theme are restored on exit.
- **Sandbox preload.** Entering a story warms the snapshot cache for every
  snapshot the story references before the first scene renders.
- **Thumbnails.** A "Capture thumbnails" action screenshots every scene for
  the scene-menu grid.
- Camera moves reuse the shared `scene/camera_motion.py` helpers, which the
  Fly-through now also uses. Authoring guide: `docs/user_guide/story_mode.md`;
  design notes: `docs/project/story_mode_design.md`.

#### Library panel

- The Library panel sorts entries by file type with dividers, and supports
  multiple `sage_library` folders.

### Changed

- User stories in `sage_stories/` are no longer tracked in the repository —
  they stay local to the machine. Stories that should ship with the package
  belong in `sage_viewer/examples/`.
- The Story Mode HUD no longer shows a close cross, preventing accidental
  exits mid-presentation.

---

## [1.2.1] — 2026-06-25

> **Note:** the `1.2.0` artifact on PyPI was built from the wrong commit (the
> release tag pointed at a pre-release merge) and is missing the changes below.
> `1.2.1` is the first complete 1.2.x release. The `1.2.0` PyPI release has been
> yanked.

The following changes were intended for 1.2.0 and ship in 1.2.1:

### Changed

#### Pop-outs (terminal + library) resize freely, with a fullscreen toggle

The floating pop-out cards (console / terminal pop-out and library media items) could only
be shrunk, and growth was capped by `max-width` / `max-height` limits — the terminal hit a
~60% width wall and library cards couldn't widen past 540px or grow their media past `60vh`.

- **Removed the size caps.** Both card types are now `resize:both` with only small
  `min-width` / `min-height` floors, so they can be dragged to any size up to the viewport.
- **Library cards are flex columns** whose media (`<img>` / `<video>`) scales with
  `object-fit:contain` to fill the resized card, vertically as well as horizontally.
- **New fullscreen button** (`mdi-fullscreen`, beside the close button on each pop-out)
  toggles a `sage-popout-max` class that pins the card to fill the VTK render area; the glyph
  flips to `mdi-fullscreen-exit` and clicking again restores the previous size / position.
  Handled client-side in `sage_viewer.js` with the CSS in `sage_theme.css`.
- **Galaxy / Group info panels stay fixed-size but no longer squish in recordings.** The
  recording compositor (`_draw_info_panel`) drew labels left-aligned and values right-aligned
  at a fixed width, so long rows collided. It now measures each row and sizes the card to the
  widest `label + gap + value`, capped to the frame, so every field stays legible.
- **Static assets are cache-busted** (`?v=<mtime>` on `sage_viewer.js` / `sage_theme.css`)
  so client-side changes take effect on server restart instead of replaying a stale cached
  copy — this is why the fullscreen toggle initially appeared to do nothing.

#### Switching models now carries over the current view settings

Previously, switching the primary model (Models menu) reset the new model to its defaults:
snapshot jumped to z=0 and all filters, structure / colour modes, colormaps, opacities and
layer visibility reverted to factory values.  Now the full UI state transfers to the model
you switch to, and the settings apply to that model:

- **Filters, structure, colour modes, colormaps, opacities, layer visibility** are captured
  from the outgoing model and re-applied to the new one via the existing per-box profile
  machinery (`save_profile` / `load_profile`), with `state.dirty(*BOX_PROFILE_KEYS)` forcing
  every change handler to re-run against the new primary's layers.
- **Redshift (not raw snapshot index) is preserved.**  The outgoing model's current redshift
  is mapped onto the new model's snapshot list via `SnapshotTable.z_to_snap()` (closest
  match, clamped to range).  Models that share a snapshot list land on the identical snap;
  models with different lists (e.g. miniMillennium 64 snaps ↔ microUchuu 50 snaps) land on
  the snapshot closest in cosmic time rather than the same slider position.
- The new model's stored side-by-side profile (`_profiles[name]`) is updated to the carried
  state so a later Side-by-Side activation restores the same view.

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
#### Console commands — environment / type filters now do what they say

- **"show only clusters" (or any single class) now turns every other class off**,
  including pairs. Previously the "show only …" handler never touched the pairs
  flag, so pairs stayed visible.
- **"pair(s)" is its own class.** The parser mapped pairs into the isolated
  bucket, so "show only pairs" actually showed isolated. It now drives
  `env_show_pairs` correctly.
- **"show only centrals" / "show centrals" work.** A greedy "show only …" regex
  swallowed centrals/satellites (→ "unknown environment class"), and plain
  "show centrals" wasn't matched at all despite being documented. Both are fixed.

#### Terminal pop-out re-fits when resized

Resizing (or maximising) the console terminal pop-out grew the card but left the
xterm at its original size, so the terminal filled only part of the window. The
pop-out now attaches a `ResizeObserver` that calls the xterm `FitAddon` on every
resize (mirroring the wizard terminal), so the terminal always fills the card.

#### Recording — playback smoothness (root-cause investigation, two-session fix)

This section documents a chain of bugs that were introduced and resolved over two sessions.
The full causal chain is recorded here so it is not repeated.

**Stage 1 — original symptom:** Recording during snapshot playback was choppy because
`_record_loop` captured the pre-rendered overlay JPEGs and duplicated each 3 fps frame to
fill the 30 fps output.  Fix: dedicated VTK capture path reads directly from the render
window via `_vtk_to_pil()`.

**Stage 2 — double-play regression:** After the Stage 1 fix, recordings played through the
snapshot sequence twice when `is_repeat` was enabled.  Root cause: `_record_loop` followed
`state.snap_num`, which `_image_playback` loops indefinitely on repeat.  Fix: introduced
`_pb_order` — a one-pass list built from the starting snapshot to the last snapshot — and
`_pb_done` flag that stops capture after the list is exhausted.

**Stage 3 — live-recording slowdown:** With a 30 fps recording active, moving the camera on
a single snapshot (no playback) became sluggish.  Root cause: `_vtk_to_pil()` calls
`rw.SetOffScreenRendering(1)` + `rw.Render()` every recording tick, blocking the asyncio
event loop at 30 Hz and competing with interactive rendering.  Fix: added
`_vtk_to_pil_passive()`, which reads the last completed framebuffer via
`vtkWindowToImageFilter` with `ShouldRerenderOff()` / `ReadFrontBufferOff()` — no extra
`Render()` call.  Live recording with no rotation now uses the passive path; rotation and
snap changes still use `_vtk_to_pil()`.

**Stage 4 — rotation double-step:** Both `_rotate_loop` (toolbar.py, 12 Hz) and
`_record_loop` applied a camera rotation per tick.  Result: rotation rate doubled during
recording.  Fix: `_rotate_loop` checks `state.recording_active` at each tick and skips both
the rotation step and the `_push()` call when True.  The recording loop owns all camera
movement while a recording is active; `_rotate_loop` resumes ownership when recording stops.

**Stage 5 — playback smoothness regression (this session):** After Stage 2–4, playback
recordings were choppy again at any FPS.  Root cause had two independent components:

- *Pre-render phase interference:* `playback_active=True` is set by `_render_frames()` as
  soon as the first frame is pre-rendered, which is well before `_image_playback()` starts.
  Because `_record_loop` started its `_pb_order` pass the moment it saw
  `playback_active=True`, `_pb_idx` advanced through 10–30 snaps during the pre-render
  phase (several seconds at 30 fps).  When `_image_playback` finally started, recording
  was already deep into the sequence and the camera angles were mismatched (pre-render
  restores the camera to its starting position at the end; recording had already baked in
  extra rotation from the pre-render window).

- *PIL caching eliminated VTK temporal variation:* The Stage 3 optimisation cached the raw
  PIL image for frames where neither snap nor rotation changed (up to 9 out of every 10
  frames at 1× speed without rotation).  VTK's MSAA jitter produces subtly different renders
  on successive `Render()` calls for the same scene; caching the PIL bypassed this and
  produced runs of byte-identical frames that the human eye perceives as harder / choppier
  than renders with natural inter-frame variation.

  **Final fix:** Replaced `_pb_order` with overlay-driven `state.snap_num` tracking plus a
  `prerender_busy` guard that holds capture until `_image_playback()` is actually running.
  Removed all PIL caching in the playback path; every recording frame now calls
  `_vtk_to_pil()` (force render).  One-pass detection uses end-snap rollover: when
  `state.snap_num` reaches `_pb_end_snap` the `_pb_at_end` flag is set; when `snap_num`
  subsequently changes away from the end snap (repeat wrap-around), `_pb_done` is set and
  capture stops.  `is_repeat=False` (default) still terminates naturally when
  `playback_active` goes False.

**Key invariant for future work:** `playback_active=True` does NOT mean `_image_playback()`
is running — it is also True during `_render_frames()` pre-render.  Always gate playback
recording on `prerender_busy=False`.

#### Recording — reset camera not showing all structure

`on_reset()` called `scene.camera.focus_on_boxes()` then `_sync_fof_layer()`, which
shows/hides FoF-link actors.  `scene.plotter.renderer.ResetCameraClippingRange()` was called
before the visibility change, so near/far clipping planes were computed against the wrong
actor set and some geometry was clipped out of view.  Fix: moved
`ResetCameraClippingRange()` to after `_sync_fof_layer()`.

#### Recording — galaxy/group info card absent from output frames

The Galaxy Information and Group Information overlay cards were being composited during
screenshots but not during recording.  Root cause: `_composite_overlays()` was accidentally
dropped from `_save_frame()` during a `_record_loop` refactor.  Fix: re-added
`_composite_overlays(raw).save(...)` as the final step of `_save_frame()` so every captured
frame, regardless of recording mode, has the same overlay compositing as a screenshot.

Note: highlight markers (Highlight Galaxy / Highlight Members) are baked into the
pre-rendered frames via `_render_frames()` and are therefore always present in recordings.
Info cards are composited separately from current `state` at capture time.

#### Launch Mode terminal — persistent 1-row sliver (root-cause investigation)

Three successive fixes were required before the sliver was eliminated.  The full history is
recorded here to avoid re-treading the same ground.

**Attempt 1 — height guard:** `_initWizTerm()` polled until `container.offsetWidth > 0` but
did not check height.  In the VCard's `display:flex;flex-direction:column` layout, height
resolves after width, so the poll could pass with `offsetHeight=0`.  `fitAddon.fit()` then
called `getComputedStyle(container).height` → "0px" → 0 rows → 1-row sliver.
Fix: added `container.offsetHeight < 50` to the poll condition.

**Attempt 2 — requestAnimationFrame:** Even with the height guard passing (container had a
real height), the sliver reappeared after server hot-restarts.  Root cause: `fitAddon.fit()`
was called synchronously after `term.open()`, before xterm.js had completed its first
browser paint cycle and measured character cell dimensions (`actualCellHeight` was 0).
`fitAddon.proposeDimensions()` returns `undefined` when cell height is 0; `fit()` silently
no-ops; the terminal keeps its default 1-row height.  Fix: moved the first `fit()` call into
a `requestAnimationFrame` callback (after the initial paint) with 150 ms and 500 ms deferred
re-fits as insurance.

**Attempt 3 — CSS grid (final fix):** The sliver persisted through Attempt 2 because the
root cause was not timing but layout: `display:flex;flex-direction:column` with `flex:1` on
the terminal div does not always produce a pixel height readable by `getComputedStyle()` at
the moment xterm.js needs it — the browser may report `height:auto` for flex children under
certain conditions.  `fitAddon.proposeDimensions()` calls `parseInt(height)` on that value,
which returns `NaN`, causing `fit()` to bail silently.

  **Final fix:** Changed the VCard from `display:flex;flex-direction:column` to
  `display:grid;grid-template-rows:1fr auto`.  The terminal div occupies the `1fr` row and
  the action bar occupies the `auto` row.  CSS grid always resolves grid track sizes to
  explicit pixel values before layout completes — `getComputedStyle(terminal).height` is
  always a number, never `"auto"`.  `fitAddon.fit()` reliably reads the correct height
  regardless of when it is called.  The `offsetHeight < 50` poll guard and
  `requestAnimationFrame` deferral are retained as belt-and-suspenders.

  **Rule for future layout changes in the Launch Mode card:** the terminal container
  (`sage-wiz-pty`) must always sit in a CSS context that resolves its height to an explicit
  pixel value — grid `1fr`, absolute with known `top`/`bottom`, or an explicit `height:`.
  Do not use `flex:1;min-height:0` as the sole height source for an xterm.js container.

#### Recording — finalization silently abandoned after stop

Stopping a recording produced a frames folder full of images but no output file (GIF / MOV /
PNG sequence).  Root cause: the finalization daemon thread (`_do_finalize`) had no top-level
exception handler.  Any error inside `_finalize_movie` — including the completely unguarded
`_expand_with_crossfade` call that expands playback snap files into the crossfaded frame
sequence — would kill the thread silently, leaving `state.last_movie` stuck at `"Encoding…"`
and the frames folder on disk with no assembled output.

Fix: wrapped the `_finalize_movie` call in `_do_finalize` with a `try/except` so any
failure is reported in the Record tab's "Last:" label.  Also wrapped the
`_expand_with_crossfade` call inside `_finalize_movie` with its own `try/except` so errors
from that stage surface as a readable error string rather than an uncaught exception.

#### Coords / Box tabs — Clear button now clears indicator and undoes focus

The **Clear** button in the Coords and Box tabs previously only appeared while a Draw Sphere
or Draw Box widget was actively being placed, and only removed the interactive handles — it
did not clear the grey wireframe indicator left by the Zoom operation, and did not undo the
focus region.

Fix:
- `on_clear_draw_sphere` / `on_clear_draw_box` now also call
  `scene.camera._clear_indicator()`, `scene.clear_focus()`, `state.focus_active = False`,
  and `_sync_fof_layer()`, fully reversing a Zoom + Focus action in one click.
- The Clear button visibility condition changed from `draw_sphere_active` /
  `draw_box_active` to `draw_sphere_active || focus_active` (and equivalent for box), so the
  button appears as soon as a zoom is committed — not only during active drawing.

#### Coords / Box — Reset Camera left zoom indicator wireframe on screen

Pressing **Reset Camera** after zooming to a sphere or box region left the grey wireframe
indicator actor on screen.  Root cause: `on_reset` called `_clear_draw_widgets()` (which
removes the interactive cyan draw handles) but never called
`scene.camera._clear_indicator()`, which is the separate actor placed by `zoom_to_radius()`
/ `zoom_to_box()`.  Fix: one `scene.camera._clear_indicator()` call added to `on_reset`
immediately after `_clear_draw_widgets()`.

#### Library — GIF animations started mid-way instead of from frame 0

Opening a GIF in the Library viewer showed the animation already several frames in rather
than starting from the beginning.  Root cause: the browser starts decoding and playing a GIF
as soon as the `<img>` src attribute is set, but the Vue render cycle and DOM compositing
(backdrop-filter, elevation shadow) mean the card is not visible to the user until 1–2
animation frames later.  For a 10 fps GIF, one frame is 100 ms — already past the start.

Fix: added a `MutationObserver` in `sage_viewer.js` that watches for new `<img>` elements
inside `.sage-popout` cards.  When a GIF `<img>` is detected, the observer waits two
`requestAnimationFrame` callbacks (allowing the card to be painted), then synchronously
resets `img.src = ''` followed by `img.src = originalSrc` in the same JavaScript event.
Both assignments are synchronous so no blank frame is visible; the GIF animation restarts
from frame 0 exactly when the card becomes visible to the user.

---

## [1.0.9] — 2026-06-22

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- GIF recordings no longer show visible contour lines around gaussian splat points — switched from `imageio` (no dithering) to PIL's native GIF writer with Floyd-Steinberg dithering, which distributes colour quantisation error across neighbouring pixels and produces smooth gradients instead of hard bands

---

## [1.0.8] — 2026-06-22

### Added

- **Galaxy Info and Group Info panels now appear in screenshots and recordings** — the info card is composited as a PIL overlay (matching its on-screen position at top-right) whenever it is visible at capture time, same technique already used for the console pop-out and library cards
- **Highlight actors (Highlight Galaxy / Highlight Members) now appear in playback recordings** — the pre-rendered frame cache is invalidated whenever the indicator state changes, so pressing Play after adding highlights always re-renders with them included

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- Screenshots taken while **not** in playback no longer use a stale pre-rendered JPEG from a previous playback session; they always capture the live VTK render window

---

## [1.0.7] — 2026-06-22

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- Library tab now scans `sage_library/` and `sage_outputs/` relative to the **working directory** instead of the package install location — items are found correctly when installed via `pip`
- `sage_library/` folder is created in the working directory on startup (alongside `sage_outputs/`)
- `./sage-viewer` launcher now finds whichever Python version has `trame` installed, instead of assuming the shell's default `python3` — fixes failures on macOS where multiple Python versions coexist

---

## [1.0.6] — 2026-06-22

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- Screenshots, recordings, GIFs, and catalogue exports now save to a `sage_outputs/` folder in the **current working directory** rather than inside the Python package installation (a `site-packages` subfolder), which made them inaccessible when installed via `pip`
- `.par` template no longer contains hardcoded personal paths — `OutputDir`, `SimulationDir`, and `FileWithSnapList` are now filled in dynamically from the detected or cloned SAGE26 directory
- README: replaced 47 MB and 13 MB embedded GIFs (which overran PyPI's image proxy) with text links to the animated demos on GitHub

### Added

- Launch Mode wizard: **Clone SAGE26** step now prompts for the parent directory (defaults to home folder) before cloning, so pip-installed users can choose where SAGE26 lands rather than having it hardcoded relative to CWD

---

## [1.0.4] — 2026-06-22

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- Launch Mode: clicking **×** to close now properly stops the server (`asyncio.ensure_future` instead of bare `await` in sync handler, which caused a `RuntimeWarning: coroutine was never awaited` and left the process running)

---

## [1.0.3] — 2026-06-22

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- Launch Mode: **×** button now calls `server.stop()` to shut down the process when running standalone; previously it only hid the wizard UI without terminating the server

---

## [1.0.1] — 2026-06-22

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
- GIF frames resized to canonical resolution when a mixed native/supersampled frame arrives mid-recording — prevents dimension mismatch crash
- `scipy` added to declared package dependencies (was used but omitted from `pyproject.toml`, breaking `pip install` environments)
- CI: `libgl1-mesa-glx` → `libgl1` (package renamed in Ubuntu 22+)
- CI: removed invalid `W503` ruff selector; added intentional-style codes (`E402`, `E701`, `E702`, `E401`, `C408`) to ignore list; auto-fixed `UP037`/`UP035` quoted annotations and deprecated `Callable` import
- Docs URL updated from readthedocs.io to GitHub Pages (`mbradley1985.github.io/SAGE-Viewer`)
- README image paths changed to absolute `raw.githubusercontent.com` URLs so images render on PyPI

### Added

- GitHub Actions publish workflow (`.github/workflows/publish.yml`) — builds wheel + sdist and publishes to PyPI via Trusted Publishing on every `v*` tag push; no API token needed in CI
- Docs pages: Multi-Box Comparison, Launch Mode, Recording, Library (all new)
- `docs/mkdocs.yml` nav updated with new pages

### Changed

- `docs/getting_started/installation.md`: removed broken `pip install sage-viewer` section; HPC section updated to use `install_hpc.sh` instead of conda
- `docs/getting_started/quickstart.md`: fixed "left panel" → Structure tab (right panel); "click" → double-click
- `docs/user_guide/console.md`: rewrote Terminal mode to reflect PTY backend; removed stale "no pty" limitations section
- `docs/user_guide/interface.md`: seven tabs → nine tabs; added Console and Library rows; added Multi-Box Strip section

---

## [1.0.0] — 2026-06-22

First public release on PyPI.

### Added

#### HPC install script (`install_hpc.sh`)
- Creates a Python venv and pip-installs SAGE-Viewer in editable mode in one step
- Checks Python ≥ 3.10; accepts optional positional argument for venv path on scratch filesystems
- Checks for `ffmpeg` separately and prints a `module load ffmpeg` hint if absent

#### Side-by-side multi-box comparison
- Load two or more SAGE models side-by-side via `+SBS` in the hamburger Models section
- Each box is fully independent: snapshot, filters, colormaps, opacity, layer visibility
- Box strip at the bottom of the viewport; clicking a box makes it active (green label)
- Play, step, and snapshot slider advance only the active box's snapshot
- Halo Mvir colour mode locked to Viridis for visual consistency across boxes
- Background snapshot preloading and per-snapshot KDTree pre-building

#### Launch Mode wizard (`sage_viewer/wizard/`)
- Guided setup flow for configuring and launching SAGE26
- Step chips in the header track progress (cyan = current, green = done, white = pending)
- **Rescan** button restarts the environment scan at any point
- **Create config file** option writes a new `.par` from the built-in template
- Par file editor opens side-by-side with the terminal for simultaneous editing and output review
- SAGE26 `OutputDir` is created automatically before the binary runs
- Wizard always resets cleanly when re-opened from Explore Mode

#### PTY-backed xterm.js terminal (Console tab)
- Terminal mode replaced with a real PTY (`pty.openpty()`) — full ANSI colour, cursor control, interactive programs (`vim`, `top`, `htop`, `less`) all work
- PTY sessions cleaned up automatically on app exit via `atexit` handler
- Multiple sessions, each with their own PTY process, history, mode, cwd, env, and Python interpreter

#### Interactive draw widgets — Coords and Box tabs
- **Draw Sphere**: two draggable handle balls (centre + edge) with live field updates; **Lock Sphere** commits as the active focus region
- **Draw Box**: native `vtkBoxWidget2` with face and corner handles; **Lock Box** commits; **Clear** cancels without navigating
- Both widgets centre on the camera focal point when first placed; cleared automatically on Reset Camera and model switch

#### Library pop-out improvements
- Multiple items open simultaneously as independent floating cards with diagonal cascade positioning
- GIF always restarts from frame 0 on open (unique `#N` URL fragment busts browser animation cache)
- Close reliability fixed: authoritative Python list as source of truth instead of reading stale Trame proxy state

#### Movie recording fixes
- FPS now honoured: frame written every `1/fps` seconds, reusing cached image when playback frame hasn't changed
- Encoding offloaded to a daemon thread so UI stays responsive during GIF/MOV assembly
- Intermediate frames saved as JPEG quality 95 (~10 ms/frame) instead of PNG (~100 ms/frame)
- Minimum 1 ms sleep per tick prevents event-loop starvation when frame capture exceeds `1/fps`

### Fixed

- Launch Mode on its own page could grow taller than the window (the
  run page's terminal fitting itself to a box that grew with it), which
  pushed the terminal and the box off the page.
- Every way of opening a model shows Opening and reloads the page by
  itself.
#### Launch Mode wizard
- **Back navigation**: clicking Back from any downstream step (run SAGE26, par edit, compile failure) now correctly returns to the main menu instead of the Start Fresh submenu
- UI text: "Edit the file below" → "Edit the file to the right" (par editor is side-by-side); "Running SAGE26 — output streams below" → "Running SAGE26 — output follows"
- Layout: terminal card `max-width` dynamic (1100 px solo, 860 px with par editor); choice buttons scroll within `max-height:120px`; buttons shrink to `x-small` when more than 5 choices
- xterm.js CDN entries and `wiz_active` state initialisation fixed — terminal was blank on launch via `./sage-viewer` with no `--par` flag

#### Draw Box / Draw Sphere widget placement
- Both widgets now appear centred on the camera focal point at field-of-view-appropriate size
- Box widget handles restored to constant size after each drag via `EndInteractionEvent` observer

#### Double-click galaxy selection accuracy
- Two-stage selection: find 50 nearest galaxies in 3D (KDTree), then project to screen and pick the visually closest
- Respects environment checkbox state and `_combined_mask()` so only visible galaxies are selectable

#### Trame / rendering
- `view_update()` called after `plotter.render()` in box-switch and toggle handlers so new frames reach the browser immediately
- FoF satellite→central links respect active halo filter mask, focus region, and halos-visible toggle
- Playback frame cache keyed on a `_scene_hash()` covering all filter, visibility, colormap, and focus state — cached frames never replayed after scene changes

---

## [0.3.0]

### Added

#### Embedded shell console
- Real shell via `asyncio.create_subprocess_shell`; globs, pipes, redirects, backgrounding all work
- `cd`, `pwd`, `export` handled as in-process built-ins
- Python REPL mode; SAGE natural-language command mode
- Multiple sessions, Load Script, Pop-out floating card

#### Tab-aware Focus button
- Focuses on whatever is active in the current tab (target galaxy, environment halo, coords point, or box region)

#### Dynamic colour-by dropdowns
- Only modes whose underlying field is present in the loaded model appear; rebuild automatically on model switch

#### Library tab — per-row delete
- Red trash button permanently removes the file from disk and refreshes the list immediately

#### Filter active-only architecture
- Filters only take effect when moved from full-range defaults; all galaxies visible at startup

#### Double-click everywhere
- Picker globally on; double-click populates Target tab fields and draws the red marker

#### Switching-models overlay
- Cyan-bordered overlay covers the viewport while a model is loading; rotating quip shows server is alive

### Changed
- Toolbar re-arranged: hamburger left, transport + controls right
- Right panel locked at 300 px, never scrolls
- Indicators persist across tab switches
- Structure mode simplified to three layers (outer envelope, cold-gas envelope, property shell)
- All Unicode super/subscripts replaced with ASCII across user-visible strings
- Full still-quality rendering at all times (no interactive quality reduction)

### Fixed
- Galaxy filters silently excluding low-mass galaxies — active-only architecture resolves this
- Double-click could select invisible (filtered / out-of-focus) galaxies
- Snapshot-slider crash when focus mask and filter mask have different lengths after snapshot change
- Pop-out console now actually draggable (static asset replaces inline `<script>` stripped by Vue 3)
- FoF links hidden for halos that don't pass active filters or focus region

---

## [0.2.0]

### Added

#### Multi-model support
- Scan `<sage_root>/output/` for subfolders; switch primary model from hamburger menu
- Overlay a second compatible model (same box size + snap count)
- Loading overlay + compatibility-error snackbar

#### Filters tab
- Halo filters: Mvir, Rvir, Vvir
- Galaxy filters: stellar mass, sSFR, B/T, age, BH mass, ICS mass, Type, FFB regime, CGM/Hot regime
- Reset Filters button; filters auto-disable for fields not present in the loaded model

#### Environment tab
- Halo selector + Group Info card + Highlight Members (cyan splats on FOF members)
- Field / Isolated / Group / Cluster environment-class checkboxes

#### Target tab additions
- Galaxy Info card; Highlight Galaxy toggle; Clear Indicator button

#### Structure render mode
- Multi-layer galaxy splats: cold-gas envelope (blue), outer envelope (CGM green / Hot red), property shell
- Colormap expanded to 27 maps; inline colorbar beneath each selector

#### Record tab
- Screenshots (PNG / JPG / TIFF); movies (GIF / MOV / PNG sequence)
- FPS slider, resolution selector (Native / 2× / 4×), per-session output folder

#### Camera
- Centre button; Camera bookmarks (save, restore, delete)

### Self-contained HDF5 metadata
- Cosmology, box size, and snapshot redshifts read from `model_0.hdf5` — `.par` file only needed for tree paths

### Rendering overhaul
- World-space gaussian splats (`vtkPointGaussianMapper`) with per-point `radius` array
- In-place PolyData updates across snapshot transitions

---

## [0.1.0]

### Added — Initial release
- PyVista + Trame stack (Vue 3 frontend)
- `io/` layer: lhalo_binary halo reader, SAGE HDF5 galaxy reader, snapshot table, par file parser
- `scene/` layer: Scene, HaloLayer, GalaxyLayer, CameraController
- `parallel/` loader with prefetch pool and LRU snapshot cache
- `sage-viewer` CLI entry point
- miniMillennium and microUchuu support
- Play / Pause / Stop / Reverse / Repeat transport; speed selector; snapshot slider
- Fly to halo, galaxy, coordinates, or sub-box; Focus mode; Camera bookmarks
- MkDocs Material documentation; GitHub Actions CI and docs deployment
