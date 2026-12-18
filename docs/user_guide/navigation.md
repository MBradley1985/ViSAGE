# Navigation

## Mouse and keyboard (render window)

PyVista's standard trackball controls apply inside the render window:

| Input | Action |
|---|---|
| Left drag | Rotate |
| Right drag / scroll | Zoom |
| Middle drag (or Shift + left drag) | Pan |
| **Double-click** | Select the galaxy under the cursor (the most massive one, if several) — on any tab, and inside HD |
| Single click | Nothing — pure camera interaction (no selection state change) |

## View controls

These work no matter which tab is active. **HD** and **Reset** are in the top bar; the rest are at the bottom of the icon rail. Go, Info and Isolate need a selection.

| Button | Action |
|---|---|
| Reset | Puts everything back to default and shows the whole run |
| HD | Detailed 3D model of the selection and its group — see [HD Mode](hd_mode.md) |
| Go | Flies to the selection: the galaxy, or in halo context its halo and group |
| Info | Opens or closes the selection card |
| Focus | Masks haloes and galaxies outside the current zoom region. Galaxy zooms auto-enable focus |
| Isolate | Shows only the selection, 3 h⁻¹ Mpc away as Go: the galaxy, or in halo context its halo and whole group |
| Box Centre | Places the camera AT the box centre, looking out. In a lightcone this is **Observer**, at the observer looking along the cone |

## Selecting a galaxy

Double-click a galaxy to select it. A cyan ring marks it. In the card's **Halo + group** context every member of its FOF group is ringed alike; rings that would pile up on screen merge into one. The selection is the galaxy itself, not its row: changing snapshot finds it again by its GalaxyIndex, or says it isn't there (not formed yet, or merged).

The Console also selects (`go to halo 42` selects that halo's central), and so do the card's group list and the Find list.

### The selection card

The rail's **Info** button opens the card:

| Part | What it does |
|---|---|
| Galaxy / Halo + group | What the actions apply to: the galaxy, or its host halo with the whole group |
| Go | Fly to it, 3 h⁻¹ Mpc away: the galaxy, or in halo context the halo and its group (inside HD, to it in close-up). Everything else stays shown, within a 10 h⁻¹ Mpc focus sphere |
| Isolate, HD | As the rail's Isolate and the header's HD. In **Galaxy** context HD draws just the galaxy; in **Halo + group** context, the whole group |
| Gas | HD's halo gas on or off |
| ← → | Back and forward through what you've selected |
| ‹ › | Previous / next member of the group, flying to it (the card keeps its Galaxy / Halo + group context) |
| ☆ | Up to the group's central |
| Nearest | Hop to the nearest galaxy and fly there; amber rings mark the next nearest (the next hop larger). Hopping again carries on to the nearest not yet visited, so it never bounces back |
| Zoom 3 / 5 / 10 | Fly in at that radius (h⁻¹ Mpc), with focus |
| Clear / Show indicator | Rings off or on. The galaxy stays selected, and the choice holds through HD, Gas and new selections |
| Host halo · Go to halo | The halo the central sits on, and a flight to it |
| Properties | Key properties; **All properties** lists every field (Approximate age needs SAGE's full star-formation histories, `SaveFullSFH 1`) |
| Group | Every member (central first); click one to select it and fly there |

### Keys

| Key | Action |
|---|---|
| `[` / `]` | Previous / next member of the group |
| `C` | The group's central |
| `N` | The nearest other galaxy |
| `B` / `Shift+B` | Back / forward |
| `Esc` | Cancel an HD build, or leave HD |

## Big boxes: Draw a sample

A box with more than 4 M galaxies and haloes in a snapshot opens with **Draw a sample** (Structure tab) ticked: every galaxy and halo near the camera is drawn and a thinner sample further away, each kept one enlarged to stand for the ones it replaces, so the view's brightness matches the full one. The sample is chosen again whenever the view comes to rest, and the note under the checkbox says how many are drawn. The budget is 2 M of each on a GPU and 50 k when drawing on the CPU (an HPC node without a GPU). Untick it to draw everything; screenshots, recordings, plots and exports always use every galaxy.

## Environment filter and Find

The **Environment filter** at the end of the Structure tab shows only galaxies in the ticked environments, as Van Kempen et al. (2024) classify galaxies in 2dFGRS and GAMA:

- **Clusters:** host halo of at least 10¹⁴ M☉ (Kravtsov & Borgani 2012).
- **Groups:** FOF groups with at least three members of 10⁹ M☉ or more of stars; the selection card gives their membership bin (3–5, 6–9, 10–19, 20–39, 40+).
- **Close pairs:** two galaxies of at least 10⁹ M☉ within 50 h⁻¹ kpc of each other on the sky and 500 km s⁻¹ along the line of sight (Hubble flow included), with no third galaxy that close to either. A box is seen along its z axis; a lightcone from its observer. Pairs can sit inside groups and clusters, and are *major* when the smaller has at least a quarter of the larger's stellar mass.
- **Field:** everything else.

A galaxy shows if it is in any ticked environment. The member mass is fixed, so classes don't change with the resolution cut.

**Find**, at the end of the Filters tab, lists galaxies worth a look in the current snapshot. Pick a preset, then click a result to select it and fly there. The presets are:

- most massive galaxies;
- richest groups and clusters;
- Milky Way analogues;
- close pairs;
- galaxies merging before the next snapshot;
- starbursts;
- quenched centrals;
- biggest black holes;
- feedback-free starbursts;
- radio-loud AGN, strongest jets first (jet power 10⁴² erg/s and up);
- brightest quasars;
- most gas-rich galaxies (cold gas against stellar mass);
- biggest ellipticals (B/T above 0.8);
- most intracluster light;
- strongest galactic winds;
- biggest hot atmospheres.

The menu offers only the presets this model can answer: a run without, say, feedback-free starbursts or quasar-mode accretion doesn't list them. The list updates as the snapshot changes. **Reset**, in the Filters tab's top-right corner, clears every filter.

## Track

The **Track** icon on the rail follows the selected galaxy, or its whole halo, through the snapshots of a box (not a lightcone) and plays it as a movie.

1. **Choose what to follow:** **Galaxy** or **Whole halo**. A galaxy that merges carries on with the galaxy it merged into, and the view says so.
2. **Choose snapshots:** **From** and **To**.
3. **Choose framing:** **Galaxy**, **Surroundings** or **Whole box**, and a zoom.

The switches:

- **Indicators:** rings on the followed galaxy and its group.
- **FoF links:** lines from the group's central to each member.
- **Only contributors:** shows just the galaxies that end up in what is followed.
- **Isolate:** hides everything except what is followed: the galaxy, or the halo and its group, plus the contributors when **Only contributors** is on.

**Build** renders every snapshot behind a progress card, and then the play bar plays the track. Pause to explore a snapshot live. **Save movie** writes it as GIF, MOV or PNG frames, and **Leave track** goes back to the ordinary view. Changing an option rebuilds a built track.

## Regions tab

Pick a **Sphere**, **Box** or **Slice**. What is on the tab is the active region: the count below it, and **Active region** in Plotting and Export, all use it. In a periodic box, regions wrap around the edges.

- **Fit sphere to view** and **Fit box to view** centre the shape on the view and size it to what the view shows. Pressing Enter in a field is the same as **Go**.
- **Go** isolates the region and frames it; **Clear** puts the view back. **Dim outside the region** dims the galaxies outside it (haloes outside are still hidden).
- **Create sphere**, **Create box** and **Create slice** show it in the view: drag the move icon at its centre to move it, a box's face or a sphere's rim to size it. What you drag lights up. A slice moves along its direction, and its thickness is set on the tab.
- **Slice:** pick an axis or the current view, then set the position and thickness. **Animate through the volume** moves it through the volume.
- **Save** keeps a region with its model. Click a saved name to bring it back.

Box mode and Lightcone Mode have the same tab. A lightcone also has a **Photometry** tab: see [Lightcone Mode → Synthetic photometry](lightcone.md#synthetic-photometry-sed).

## Cam (camera bookmarks)

| Control | Action |
|---|---|
| Label + Save | Save the current camera position with a name |
| Bookmarks dropdown + Go | Restore a saved camera position |
| 🗑 | Delete the selected bookmark |

## Programmatic navigation (Python API)

```python
from visage.scene.camera import CameraController

# After scene is created:
scene.camera.go_to_coords(30.0, 30.0, 30.0, distance=10.0)
scene.camera.go_to_halo(42)
scene.camera.zoom_to_box(0, 30, 0, 30, 0, 30)
scene.camera.zoom_to_radius(center=(31.25, 31.25, 31.25), radius=10.0)
scene.camera.reset()
scene.camera.go_to_box_center()
```
