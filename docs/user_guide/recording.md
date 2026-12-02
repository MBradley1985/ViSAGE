# Recording

The **Record** tab captures screenshots and movies directly from the viewer.

## Screenshots

| Setting | Options |
|---|---|
| File format | PNG · PDF · JPEG · SVG (any number on; each is saved) |
| File name | Optional; otherwise a timestamp |

Click **Take Screenshot** (or press Enter in the file-name field) to save. All files go into a single session folder created on app launch.

## Movies

| Setting | Options |
|---|---|
| Capture | **Whole window**: the ViSAGE tab exactly as you see it, with panels, top bar and cards. **View only**: the 3D view alone, cropped to the part the side panel leaves clear |
| Quality | Draft · Standard · High (default) · Maximum (see below) |
| FPS | 1 – 60 |
| Resolution | View only: Native · 2× · 4× |
| Speed | Playback speed: a preset (0.1× to 5×) or any value typed in, 0.01× to 100× |
| Rotate | Camera orbit: a preset (clockwise or anticlockwise, 15 / 30 / 60 ° s⁻¹) or any rate typed in, 0.1 to 720 ° s⁻¹ (negative or "ccw" for anticlockwise, "off" to stop) |
| Output format | GIF · MOV (H.264) · PNG sequence (any number on) |

Click **Start**, then **Stop** when done. The movie is encoded and saved to the session folder.

### Whole window

With **Whole window** the browser records the tab. On Start it asks once whether ViSAGE may record this tab; choose the tab and **Allow**. Everything on screen is recorded as it happens, including opening or closing panels. Stop with the **Stop** button or the browser's own *Stop sharing*. The video is sent to ViSAGE and turned into the chosen formats, which needs `ffmpeg`.

This works in Chrome, Edge and other Chromium browsers. Firefox and Safari ask you to pick a window or screen instead of the tab. If the browser can't record, use **View only**.

### Quality

| Quality | Window bitrate | Size | Frame JPEG | MOV (H.264 CRF) |
|---|---|---|---|---|
| Draft | 6 Mbit/s | half | 85 | 28 |
| Standard | 12 Mbit/s | full | 90 | 23 |
| High | 25 Mbit/s | full | 95 | 18 |
| Maximum | 50 Mbit/s | full | 100 | 12 |

"Full" is the screen's own pixels: on a Retina display a whole-window recording is twice the window's size. Use Draft for small GIFs.

### ffmpeg

MOV output and Whole window recordings need `ffmpeg` in your `PATH` (or the `imageio-ffmpeg` package). On HPC clusters:

```bash
module load ffmpeg
```

## Output folder

All screenshots and movies for a session are saved to a single folder named after the launch timestamp. The path is printed in the viewer's info bar on startup. Use the **Library** tab to browse and re-open saved files.

## Library

See [Library](library.md) for how to view, open, and manage recorded files.
