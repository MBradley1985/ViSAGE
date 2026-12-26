# AI Assistants

An AI assistant can drive ViSAGE: open a run, change what is shown, look
at the view, read galaxy and halo properties, write stories, and render
movies and stills. It works through MCP (the Model Context Protocol), the
open standard AI apps use for local tools, so any assistant app that
supports MCP servers can use it.

The assistant can see and change everything the viewer shows, and run
what the viewer runs (plots, exports, recordings, HD, Story Mode, Launch
Mode runs). It **can't** open the Console's terminal, update ViSAGE,
delete or rename your files, or close your session. Files it makes go into
`sage_outputs/ai/` (never over an existing file), and stories into
`sage_stories/`.

## Setting it up

Install the extra once:

```bash
pip install "sage-viewer[ai]"
```

Then add ViSAGE to your assistant app as an MCP server that runs
`visage --mcp`. Most apps take a JSON entry like this in their MCP
settings:

```json
{
  "mcpServers": {
    "visage": { "command": "visage", "args": ["--mcp"] }
  }
}
```

Command-line assistants usually have an `mcp add` command, e.g.
`<assistant> mcp add visage -- visage --mcp`. If `visage` isn't on the
app's PATH, give its full path (`which visage`).

## Three ways to work

- **Your own session.** Start ViSAGE as usual and open it in your
  browser. Ask the assistant to attach: it finds the ViSAGEs running on
  this machine (`sessions`, `attach`) and drives yours while you watch.
  It never closes it.
- **Its own, with a window.** The assistant starts a ViSAGE of its own
  (`start`, with a run's `.par` file, a lightcone, or neither for Launch
  Mode) and opens it in your browser, so you can watch.
- **Its own, without a window.** The same with `window` off: nothing
  opens, and it works on a machine with no display (e.g. an HPC node).

A ViSAGE the assistant started stops when the assistant app closes (or
when asked to `stop`).

## What it can do

| Tool | Does |
| --- | --- |
| `sessions`, `attach`, `start`, `stop` | Choose or start the ViSAGE to drive |
| `status`, `help` | What is shown; how to drive it and the Console commands |
| `command` | A [Console](console.md) command, e.g. `show only clusters` |
| `get_state`, `set_state` | Every setting the panels have (snapshot, filters, colours, selection, HD, ...) |
| `controls`, `press` | The buttons |
| `camera` | Read or move the camera |
| `screenshot` | See the view (and keep it as a PNG) |
| `table` | Galaxy or halo properties of a snapshot, filtered and sorted |
| `stories`, `save_story` | Read and write [Story Mode](story_mode.md) stories |
| `render`, `job` | Render a story as a movie or stills, in the background |

A tool that changes the view waits until the change is drawn, so the next
screenshot shows it.

## How it works

Each ViSAGE serves one extra route on its own port, answering only this
machine and only requests carrying the session's token. The port and
token are in a session file in `~/.config/visage/sessions/` (readable by
you alone), written when ViSAGE starts and removed when it stops.
`visage --mcp` reads these files to find and attach to a running ViSAGE.

Set `VISAGE_AI=0` to turn this off.
