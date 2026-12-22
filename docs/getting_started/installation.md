# Installation

## Requirements

- Python >= 3.11, on macOS, Linux or Windows
- A SAGE26 or SAGEswarm output directory (HDF5 format) and merger trees (lhalo_binary or lhalo_hdf5), **or** a LightSAGE `cli_lightcone` HDF5 lightcone output

## From source (recommended until PyPI release)

```bash
git clone https://github.com/MBradley1985/ViSAGE
cd ViSAGE
pip install -e ".[dev]"
```

## Optional: observing a lightcone's light

Galaxy light comes from SAGE26 itself: run it with `MentariSEDOn 1` and
`MentariOutput 2` (its Mentari post-processing; Triani et al. 2020, 2023) and
it writes `model_sed_N.hdf5` beside each rank file, with each galaxy's
magnitudes, dust and spectra. A box shows them as they are (SAGE26's `Mag_*`,
colours, spectra); LightSAGE carries them into a lightcone. Observing a
lightcone (observed-frame magnitudes through survey filters and the
intergalactic medium, noise, mock images, spectra, fibre spectroscopy) needs
astropy, which is **not** installed by default:

```bash
pip install "sage-viewer[sed]"      # or, from source:  pip install -e ".[sed]"
```

**Launch Mode does this for you:** LightSAGE's **Install** button installs
astropy into ViSAGE's Python. There is no stellar-population code or data to
install. Without SAGE26's SED files ViSAGE makes no magnitudes, spectra or
mock images, and says why; nothing falls back.

## Verifying the install

```bash
visage --version
```

## Windows

```powershell
py -m pip install sage-viewer
visage
```

The viewer runs natively on Windows: Explore and Lightcone modes, Story Mode,
recording (a bundled ffmpeg is installed for MOV output), and the Console,
which opens PowerShell.

The [Launch Mode](../user_guide/launch_mode.md) flows, SAGE26, SAGEswarm and
LightSAGE, compile and run Unix C/C++ code (make/CMake, MPI, HDF5, GSL,
Boost, bash scripts) that does not build with Windows compilers. On Windows,
ViSAGE runs those tools inside **WSL** (Windows Subsystem for Linux)
automatically. The checkouts stay on your Windows drive, so
`C:\Users\you\SAGE26` is `/mnt/c/Users/you/SAGE26` inside WSL, and the
native viewer reads SAGE's output directly. One-time setup:

1. In an **administrator** PowerShell, run `wsl --install`, then restart Windows.
2. Open the new **Ubuntu** app once and create a Linux user name and password.
3. Run `visage`; if Linux build tools are missing, the home page offers
   **Install Linux build tools**. This runs `apt-get` inside WSL (as root, so
   there is no password prompt) to install the compilers and libraries all
   three tools need.

Notes:

- Clone the tools from Launch Mode rather than with Git for Windows.
  Git for Windows converts the bash scripts to Windows line endings, which
  bash cannot run. Launch Mode warns you if it finds a checkout like that.
- WSL gets half of the machine's RAM by default. For large SAGEswarm runs,
  raise it with a `memory=` line in `%UserProfile%\.wslconfig`.
- Alternatively, install and run ViSAGE entirely inside WSL. It then behaves
  exactly as on Linux, and your Windows browser reaches
  `http://localhost:8080` as usual.

### If the view feels slow on Windows

ViSAGE renders every frame on the server, JPEG-encodes it and streams it to
the browser. At startup on Windows it prints
`Tuning : 1 ms timer resolution, power throttling off`. Those two settings
stop Windows from delaying the frame loop. If the view still lags:

- Run `visage --perf` and move the camera. Each line splits a frame into
  `render` (GPU drawing), `frame` (render + readback + JPEG encode) and
  `between` (input handling, sending, waiting for the next frame), with the
  frame rate and size. A `frame` time well above `render` means the
  CPU-side encode is the cost. A large `between` means something else
  (background loading, the network, the browser) is the bottleneck.
- Check that the `GPU :` line names your discrete card. If it doesn't,
  restart ViSAGE once after the first launch sets the graphics preference.
- On a laptop, plug in and choose **Best performance** in Windows power
  settings. On battery, Windows lowers CPU clocks, which slows encoding.
- A smaller browser window means smaller frames and higher frame rates.
- Run `visage --diagnose --par your.par` and send the
  `visage_diagnostics.txt` it writes. It checks the GPU, times each step
  of a frame, and opens ViSAGE in your browser to measure whether the
  browser keeps up while the view turns and while you drag it.
- Frames are JPEG quality 95.
  `VISAGE_JPEG_QUALITY` (50–100) sets it:
  lower sends smaller frames, for a slow link or browser.

## Hardware detection

ViSAGE sizes itself to the machine on every platform, and prints what it
found at startup:

```text
System   : Windows 11 (AMD64) · 16 CPUs (15 workers) · 31.8 GB RAM (cache 15.9 GB)
GPU      : NVIDIA GeForce RTX 4060 Laptop GPU/PCIe/SSE2 (OpenGL 4.6.0)
```

- **CPUs:** halo loading uses every CPU this process may run on, minus one.
  On a cluster that means the job's allocation, not the whole node.
- **Memory:** ViSAGE stays within 4 GB in all (`--memory-gb` to change it).
  Inside a Slurm job the cap is 85% of the job's memory. A box that needs
  more than the cap is refused with how much it needs; run
  `visage --prepare --par run.par` once as a batch job for big boxes.
- **GPU:** the line above names the GPU that actually renders. If OpenGL has
  fallen back to the CPU (Remote Desktop, a virtual machine, a missing
  driver), the viewer shows a warning. On a Windows laptop with integrated
  and discrete graphics, ViSAGE sets the Windows "High performance" graphics
  preference for Python so the discrete GPU renders. See `--gpu` under
  [Configuration](configuration.md).

## Remote / HPC installation

One script does everything on a Slurm cluster, with no display needed:

```bash
./visage-hpc.sh
```

The first time, it finds Python 3.11+ (loading your site's Python module
where it knows it, or `PYTHON=/path/to/python3`), makes a venv and installs
ViSAGE into it (editable, so `git pull` updates it), and asks where SAGE26
and LightSAGE live. Jobs use your default Slurm account and partition; to
choose others, set them before running it (sbatch reads these itself):

```bash
export SBATCH_ACCOUNT=myproject SBATCH_PARTITION=mypartition
```

Then it
asks what you want to do: run a SAGE26 box, make a lightcone (cone,
photometry and validation report), make a validation report, open ViSAGE on
a compute node, or prepare a run for viewing. It writes the Slurm scripts,
shows them with their resources for you to change, and submits them,
chained so each stage waits for the one before. Everything works from the
terminal alone; in an interactive session with a display, ViSAGE's start
page offers the same tasks in the browser first.

```bash
./visage-hpc.sh watch           # the jobs it submitted, and their logs
./visage-hpc.sh install [VENV]  # only set up or update ViSAGE's environment
```

When ViSAGE itself runs on a compute node, `watch` prints the command to
run on your own computer to open it there (an SSH tunnel through the login
node), e.g.

```bash
ssh -N -L 8765:localhost:8765 -J you@login-node you@compute-node
# then open http://localhost:8765
```

**Big runs** (miniUchuu-sized: tens of millions of galaxies and haloes a
snapshot):

- **Prepare the run once** (`Prepare a run` in the menu, or
  `visage --prepare --par run.par` in a batch job), kept in `visage_index/`
  beside the run's output and used only while the run's files are
  unchanged:
  - the **halo index**, its scratch file on the node's own disk (`$JOBFS`)
    when that has room;
  - the **galaxy cache**, built the way SAGE26 writes its output under MPI:
    one worker per rank file (`model_N.hdf5`), reading it front to back in
    large reads into a lean copy of the columns that loading and drawing a
    snapshot need. SAGE26 spreads every snapshot through every rank file in
    small pieces, so on a parallel filesystem (Lustre) reading a snapshot
    straight from the run is tens of thousands of small reads;
  - every snapshot's **glow crowding**, one snapshot to a core.

  Viewing after that only reads, so it fits a small allocation. The menu
  submits it as two jobs, the second after the first, each sized from the
  run to its own work: the halo index and galaxy cache (4 cores, two cache
  workers to a core, as each mostly waits on Lustre; memory from the largest
  rank file, node-local disk from the trees), then the crowding (8 cores by
  default; memory from the biggest snapshot). Each prints how many cores it
  kept busy. miniUchuu (64 rank files, ~20 M galaxies a
  snapshot) on an OzSTAR CPU node with 8 cores: about 19 minutes.
- **Level of detail** comes on by itself when a snapshot holds more than
  4 M galaxies and haloes: everything near the camera is drawn, and a thinner
  sample further away, each kept point enlarged to stand for the ones it
  replaces, chosen again whenever the view comes to rest. The budget is 2 M
  of each on a GPU and 50 k when drawing on the CPU. Untick **Draw a
  sample** (Structure tab) to draw everything. Screenshots, recordings,
  plots and exports always use every galaxy.
- **Viewing on a CPU node** (no GPU) draws with software OpenGL; ViSAGE
  notices and skips anti-aliasing there.
- **Memory:** in a Slurm job ViSAGE keeps within the job's own allocation
  (its cgroup), what Slurm stops a job for.

## Dependencies

| Package | Purpose |
|---|---|
| pyvista | 3D rendering (VTK wrapper) |
| trame | Web UI server |
| trame-vtk | Streams PyVista render window to browser |
| trame-vuetify | Vuetify 3 UI components |
| h5py | Reads SAGE HDF5 galaxy output |
| numpy | Array operations |
| scipy | KDE density computation, KDTree navigation |
| joblib | Parallel halo file loading |
| pywinpty | *Windows only* — real terminal for Launch Mode and the Console |
| imageio-ffmpeg | *Windows only* — bundled ffmpeg for MOV recording |
| astropy | *Optional* (`[sed]`) — observing a lightcone's light (photometry, mock images, spectra) |
