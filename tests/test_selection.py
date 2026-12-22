"""The selection: card, ring, host halo, following a galaxy in time."""

from __future__ import annotations

import gc

import numpy as np
import pytest

# (several tests edit the snapshots they loaded)
pytestmark = pytest.mark.usefixtures("keep_snapshots")


@pytest.fixture
def panel(mini_par_path, tmp_path):
    from trame.app import get_server
    from trame.ui.vuetify3 import SinglePageLayout

    from visage.scene.scene import Scene
    from visage.ui.navigation_panel import build_navigation_panel
    from visage.ui.selection import build_selection, selection_card

    scene = Scene(str(mini_par_path), off_screen=True)
    server = get_server(f"test_sel_{tmp_path.name}", client_type="vue3")
    server.controller.view_update = lambda *a, **k: None
    with SinglePageLayout(server) as layout:
        with layout.content:
            selection_card(server)
            build_navigation_panel(server, scene)
            build_selection(server, scene)
    server.state.ready()
    yield server, scene
    scene.plotter.close()
    gc.collect()


def _group(scene, members, central):
    """Make `members` one FOF group with `central` on halo 0."""
    halos, galaxies = scene.active_model.loader.get(scene.current_snap)
    galaxies.central_id[:] = np.arange(1, galaxies.count + 1)
    galaxies.central_id[members] = 99
    galaxies.gal_type[members] = 1
    galaxies.gal_type[central] = 0
    halos.positions[0] = galaxies.positions[central]
    return halos, galaxies


def test_selecting_a_galaxy_fills_the_card_and_marks_it(panel):
    server, scene = panel
    state = server.state
    _group(scene, [2, 4, 6], central=4)
    state.nav_gal_idx = 6
    state.flush()
    # Selected (ringed), but the card waits for Show info.
    assert state.sel_active and not state.sel_show
    ctrl = server.controller
    ctrl.sel_toggle_card()
    assert state.sel_show
    assert state.sel_title == "Galaxy row 6"
    assert "Satellite" in state.sel_sub
    # Group list: central first, the selected one flagged.
    assert state.sel_members[0]["idx"] == 4
    assert [m["idx"] for m in state.sel_members if m["current"]] == [6]
    # Host halo: the one the central sits on, not the nearest visible one.
    assert state.nav_halo_idx == 0
    # Galaxy context: just the galaxy ringed; Halo + group: every member.
    marker = scene.camera.marker
    assert marker.active and len(marker.members) == 0
    state.sel_kind = "halo"
    state.flush()
    assert len(marker.members) == 2 and marker.member_style == "full"


def test_typing_a_halo_selects_its_central(panel):
    server, scene = panel
    state = server.state
    _group(scene, [1, 3], central=3)
    state.nav_gal_idx = 1
    state.flush()
    state.nav_halo_idx = 5
    state.flush()  # a halo with no galaxy on it: selection stays
    assert state.sel_title == "Galaxy row 1"
    halos, galaxies = scene.active_model.loader.get(scene.current_snap)
    halos.positions[7] = galaxies.positions[3]
    state.nav_halo_idx = 7
    state.flush()
    assert state.nav_gal_idx == 3


def test_the_selection_follows_the_galaxy_through_snapshots(panel):
    server, scene = panel
    state = server.state
    model = scene.active_model
    now = model.loader.get(63)[1]
    before = model.loader.get(62)[1]
    now.galaxy_id[:] = np.arange(1000, 1000 + now.count)
    before.galaxy_id[:] = np.arange(5000, 5000 + before.count)
    before.galaxy_id[11] = now.galaxy_id[4]  # galaxy 4 is row 11 before
    state.snap_num = 63
    state.nav_gal_idx = 4
    state.flush()
    state.snap_num = 62
    state.flush()
    assert state.nav_gal_idx == 11 and not state.sel_note
    before.galaxy_id[11] = -1  # gone: not formed yet / merged
    state.snap_num = 63
    state.flush()
    state.snap_num = 62
    state.flush()
    assert "Not in this snapshot" in state.sel_note


def test_the_selection_follows_a_merger_and_keeps_its_context(
    panel, monkeypatch
):
    import visage.utils.track as track

    server, scene = panel
    state = server.state
    model = scene.active_model
    before = model.loader.get(62)[1]
    now = model.loader.get(63)[1]
    before.galaxy_id[:] = np.arange(5000, 5000 + before.count)
    now.galaxy_id[:] = np.arange(1000, 1000 + now.count)
    # Galaxy 5011 (row 11 at 62) has merged into 1004 (row 4) by 63.
    monkeypatch.setattr(
        track,
        "follow",
        lambda *a, **k: track.Track(snaps=[62, 63], galaxy_id=[5011, 1004]),
    )
    scene.set_snapshot(62)
    state.snap_num = 62
    state.nav_gal_idx = 11
    state.flush()
    state.sel_kind = "halo"
    state.flush()
    kind = state.sel_kind
    state.snap_num = 63
    state.flush()
    assert state.nav_gal_idx == 4
    assert "merged into galaxy 1004" in state.sel_note
    assert state.sel_kind == kind
    # Back before the merger: the galaxy picked, not what it became.
    state.snap_num = 62
    state.flush()
    assert state.nav_gal_idx == 11 and state.sel_kind == kind


def test_hd_offers_its_galaxies_for_picking(panel):
    server, scene = panel
    state, ctrl = server.state, server.controller
    _group(scene, [0, 3, 5], central=0)
    state.nav_gal_idx = 0
    state.flush()
    state.sel_kind = "halo"  # the whole group in HD
    state.flush()
    ctrl.toggle_hd()
    state.flush()
    idx, pos = ctrl.hd_pick_candidates()
    assert {0, 3, 5} <= set(idx) and len(pos) == len(idx)
    # The ring stays on the selection in HD.
    assert scene.camera.marker.active
    ctrl.toggle_hd()
    state.flush()


def test_nothing_is_selected_at_startup(panel):
    server, scene = panel
    state = server.state
    assert state.nav_gal_idx is None and not state.sel_show
    assert not state.hd_gas  # gas starts off (the card's Gas button)
    assert not scene.camera.marker.active


def test_selecting_by_typed_index_and_info(panel):
    server, _ = panel
    state, ctrl = server.state, server.controller
    state.sel_q_gal = "7"
    ctrl.sel_query("galaxy")
    assert state.nav_gal_idx == 7 and state.sel_active
    ctrl.sel_clear_marker()  # rings off, selection kept
    marker = server_scene_marker(panel)
    assert state.sel_active and not marker.enabled
    state.nav_gal_idx = 3  # stays off through a new selection
    state.flush()
    assert not marker.enabled
    ctrl.sel_clear_marker()  # and back on
    assert marker.enabled
    ctrl.sel_close()
    assert not state.sel_show
    ctrl.show_galaxy_info()  # Console "galaxy info": the card, all open
    assert state.sel_show and state.sel_info_open and state.sel_info_items


def server_scene_marker(panel):
    return panel[1].camera.marker


def test_isolate_follows_the_galaxy_or_halo_context(panel):
    """A halo selected (Console `halo N`, Go to halo, the card's switch)
    isolates the halo with its whole group; a galaxy, just the galaxy."""
    server, scene = panel
    state, ctrl = server.state, server.controller
    _group(scene, [2, 4, 6], central=4)
    gl = scene.active_model.galaxy_layer
    # Selecting the halo: its central, in halo context.
    state.nav_halo_idx = 0
    state.flush()
    assert state.nav_gal_idx == 4 and state.sel_kind == "halo"
    assert state.sel_title == "Halo row 0"
    ctrl.toggle_isolate()
    state.flush()
    assert sorted(np.flatnonzero(gl._focus_mask)) == [2, 4, 6]
    ctrl.toggle_isolate()
    # A galaxy picked: galaxy context, isolate keeps just it.
    state.nav_gal_idx = 6
    state.flush()
    assert state.sel_kind == "galaxy" and state.sel_title == "Galaxy row 6"
    ctrl.toggle_isolate()
    state.flush()
    assert list(np.flatnonzero(gl._focus_mask)) == [6]
    ctrl.toggle_isolate()
    # The card's switch back to the halo.
    state.sel_kind = "halo"
    state.flush()
    assert state.sel_title == "Halo row 0"


def test_hd_frames_the_selected_galaxy_not_the_central(panel):
    """A pair, the satellite selected: HD draws both but centres on the
    satellite; in halo context it frames the group around the central."""
    server, scene = panel
    state, ctrl = server.state, server.controller
    _, galaxies = _group(scene, [1, 8], central=1)
    galaxies.positions[8] = galaxies.positions[1] + [0.15, 0.0, 0.0]
    off = scene.active_model.offset
    state.nav_gal_idx = 8
    state.flush()
    ctrl.toggle_hd()
    state.flush()
    cam = scene.plotter.camera
    assert np.allclose(cam.focal_point, galaxies.positions[8] + off, atol=1e-5)
    ctrl.toggle_hd()
    state.flush()
    state.sel_kind = "halo"
    state.flush()
    ctrl.toggle_hd()
    state.flush()
    assert np.allclose(cam.focal_point, galaxies.positions[1] + off, atol=1e-5)
    ctrl.toggle_hd()
    state.flush()


def test_browsing_members_central_neighbour_and_history(panel):
    server, scene = panel
    state, ctrl = server.state, server.controller
    _group(scene, [2, 4, 6], central=4)
    state.nav_gal_idx = 2
    state.flush()
    order = [m["idx"] for m in state.sel_members]  # central first
    assert order[0] == 4
    nxt = order[(order.index(2) + 1) % 3]
    ctrl.sel_step(1)
    assert state.nav_gal_idx == nxt != 4
    ctrl.sel_central()
    assert state.nav_gal_idx == 4
    # Back and forward through what was selected.
    ctrl.sel_history(-1)
    assert state.nav_gal_idx == nxt
    ctrl.sel_history(-1)
    assert state.nav_gal_idx == 2 and not state.sel_can_back
    ctrl.sel_history(1)
    ctrl.sel_history(1)
    assert state.nav_gal_idx == 4 and not state.sel_can_fwd
    # Nearest: the closest other galaxy.
    _, galaxies = scene.active_model.loader.get(scene.current_snap)
    galaxies.positions[9] = galaxies.positions[4] + 1e-4
    galaxies.positions[11] = galaxies.positions[4] + 3e-4
    ctrl.sel_nearest()
    assert state.nav_gal_idx == 9
    marker = scene.camera.marker
    assert len(marker.near) == 5  # the next hops ringed
    # Hopping on doesn't bounce back to 4 (nearest to 9) but carries on.
    ctrl.sel_nearest()
    assert state.nav_gal_idx == 11


def test_find_presets_list_galaxies_to_select(panel):
    from visage.utils.find import PRESETS

    server, scene = panel
    state, ctrl = server.state, server.controller
    _group(scene, [2, 4], central=4)
    _, galaxies = scene.active_model.loader.get(scene.current_snap)
    for key in PRESETS:
        state.find_preset = key
        state.flush()
        assert isinstance(state.find_results, list)
    state.find_preset = "massive"
    state.flush()
    res = state.find_results
    top = int(np.argmax(galaxies.stellar_mass))
    assert res and res[0]["idx"] == top
    # A close pair (Van Kempen et al. 2024): 20 h^-1 kpc apart on the sky,
    # both above 1e9 Msun, and nothing else that close.
    galaxies.positions[2] = galaxies.positions[4] + [0.02, 0.0, 0.0]
    galaxies.stellar_mass[[2, 4]] = 1e10
    galaxies.__dict__.pop("_environment", None)
    state.find_preset = "pairs"
    state.flush()
    assert [r["idx"] for r in state.find_results][:1] in ([2], [4])
    ctrl.find_select(top)
    assert state.nav_gal_idx == top and state.sel_active
    # ...and the view flies to it.
    off = scene.active_model.offset
    assert np.allclose(
        scene.plotter.camera.focal_point,
        galaxies.positions[top] + off,
        atol=1e-3,
    )


def test_member_rings_merge_when_they_pile_up():
    from visage.scene.selection_marker import merge_rings

    c, r = merge_rings(
        [[0, 0], [3, 0], [100, 100], [104, 101], [300, 0]],
        10.0,
        avoid=[300, 2],
        avoid_r=15,
    )
    assert len(c) == 2  # two piles merged, the one on the target hidden
    assert np.all(r >= 10.0) and np.all(r <= 30.0)


def _props(state):
    return {p["label"]: p["value"] for p in state.sel_props}


def _ids(scene):
    model = scene.active_model
    now, before = model.loader.get(63)[1], model.loader.get(62)[1]
    now.galaxy_id[:] = np.arange(1000, 1000 + now.count)
    before.galaxy_id[:] = np.arange(5000, 5000 + before.count)
    return now, before


def test_the_selection_holds_during_playback(panel):
    """Image playback moves snap_num while the scene stays put: the card
    must keep showing the same galaxy, not whatever has its row."""
    server, scene = panel
    state = server.state
    now, before = _ids(scene)
    before.galaxy_id[11] = now.galaxy_id[4]
    state.snap_num = 63
    state.nav_gal_idx = 4
    state.flush()
    state.snap_num = 62  # scene.current_snap stays 63
    state.flush()
    assert state.sel_title == "Galaxy 1004"


def test_nothing_acts_on_a_galaxy_that_isnt_there(panel):
    server, scene = panel
    state, ctrl = server.state, server.controller
    _ids(scene)
    state.snap_num = 63
    state.nav_gal_idx = 4
    state.flush()
    scene.active_model.set_snapshot(62)
    state.snap_num = 62
    state.flush()
    assert "Not in this snapshot" in state.sel_note
    assert state.nav_gal_idx is None
    ctrl.sel_nearest()  # nothing to hop from
    ctrl.sel_step(1)
    assert state.nav_gal_idx is None


def test_rings_sit_where_galaxies_are_drawn_across_the_box_edge(panel):
    server, scene = panel
    state = server.state
    _, galaxies = scene.active_model.loader.get(scene.current_snap)
    galaxies.central_id[:] = np.arange(1, galaxies.count + 1)
    galaxies.central_id[[2, 4]] = 99
    galaxies.gal_type[2], galaxies.gal_type[4] = 1, 0
    box = scene.active_model.box_size
    galaxies.positions[4] = [box - 0.05, 30, 30]
    galaxies.positions[2] = [0.05, 30, 30]
    halos, _ = scene.active_model.loader.get(scene.current_snap)
    halos.positions[0] = galaxies.positions[4]  # the group's host halo
    state.nav_gal_idx = 2
    state.flush()
    state.sel_kind = "halo"  # the whole group ringed
    state.flush()
    off = scene.active_model.offset
    assert np.allclose(scene.camera.marker.target, galaxies.positions[4] + off)
    assert np.allclose(
        scene.camera.marker.members[0], galaxies.positions[2] + off
    )


def test_history_has_one_entry_per_galaxy_across_snapshots(panel):
    server, scene = panel
    state, ctrl = server.state, server.controller
    now, before = _ids(scene)
    before.galaxy_id[11] = now.galaxy_id[4]
    state.snap_num = 63
    state.nav_gal_idx = 7
    state.flush()
    state.nav_gal_idx = 4
    state.flush()
    scene.active_model.set_snapshot(62)
    state.snap_num = 62
    state.flush()
    scene.active_model.set_snapshot(63)
    state.snap_num = 63
    state.flush()
    ctrl.sel_history(-1)  # straight back to 7
    assert state.nav_gal_idx == 7


def test_a_long_fly_with_focus_on_still_draws(panel):
    """Go far away with a focus region up: the depth range is refitted
    (it collapsed to ~1e-18 and the view went black)."""
    server, scene = panel
    state, ctrl = server.state, server.controller
    _, galaxies = scene.active_model.loader.get(scene.current_snap)
    a, b = 0, int(
        np.argmax(
            np.linalg.norm(galaxies.positions - galaxies.positions[0], axis=1)
        )
    )
    state.nav_gal_idx = a
    state.flush()
    ctrl.sel_go()
    state.nav_gal_idx = b
    state.flush()
    ctrl.sel_go()
    near, far = scene.plotter.camera.clipping_range
    cam = scene.plotter.camera
    dist = np.linalg.norm(np.subtract(cam.position, cam.focal_point))
    assert near > 1e-9 and far > dist


def test_changing_model_or_box_clears_the_selection(panel):
    server, _ = panel
    state, ctrl = server.state, server.controller
    state.nav_gal_idx = 3
    state.flush()
    ctrl.sel_reset()
    assert not state.sel_active and state.nav_gal_idx is None


def test_info_button_needs_a_selection(panel):
    server, _ = panel
    state, ctrl = server.state, server.controller
    ctrl.sel_toggle_card()  # nothing selected: says so, no card
    assert not state.sel_show and state.notice_show
    state.nav_gal_idx = 3
    state.flush()
    ctrl.sel_toggle_card()
    assert state.sel_show


def test_reverse_boxes_reverse_the_colormaps(panel):
    server, scene = panel
    state = server.state
    state.galaxy_color_mode = "ssfr"  # (snaps to its default colormap)
    state.flush()
    state.halo_colormap = "viridis"
    state.galaxy_colormap = "plasma"
    state.flush()
    state.halo_cmap_reverse = True
    state.galaxy_cmap_reverse = True
    state.flush()
    assert scene.halo_layer.colormap == "viridis_r"
    assert scene.galaxy_layer.colormap == "plasma_r"
    state.galaxy_colormap = "magma"  # a new colormap stays reversed
    state.flush()
    assert scene.galaxy_layer.colormap == "magma_r"
    state.galaxy_cmap_reverse = False
    state.flush()
    assert scene.galaxy_layer.colormap == "magma"


def test_moving_through_the_group_flies_to_each_member(panel):
    server, scene = panel
    state, ctrl = server.state, server.controller
    _, galaxies = _group(scene, [2, 4, 6], central=4)
    off = scene.active_model.offset
    state.nav_gal_idx = 4
    state.flush()

    def at(k):
        return np.allclose(
            scene.plotter.camera.focal_point,
            galaxies.positions[k] + off,
            atol=1e-4,
        )

    ctrl.sel_step(1)
    k = int(state.nav_gal_idx)
    assert k != 4 and at(k)
    ctrl.sel_select(6)  # clicked in the group list
    assert state.nav_gal_idx == 6 and at(6)
    ctrl.sel_central()
    assert state.nav_gal_idx == 4 and at(4)


def test_find_offers_only_what_the_model_has(panel):
    """Find's menu lists only presets the loaded galaxies can answer: none
    for fields the model doesn't write (or no galaxy qualifies)."""
    from visage.utils.find import available, find

    server, scene = panel
    state = server.state
    _, galaxies = scene.active_model.loader.get(scene.current_snap)
    galaxies.ffb_regime[:] = 0
    galaxies.heating[:] = 0.0
    galaxies.extra.pop("QuasarModeBHaccretionMass", None)
    keys = available(galaxies)
    assert "massive" in keys
    assert not {"ffb", "radio", "quasar"} & set(keys)
    galaxies.heating[0] = 43.0  # log10 erg/s: radio-loud
    assert "radio" in available(galaxies)
    assert find(galaxies, "radio")[0]["idx"] == 0
    assert {i["value"] for i in state.find_items} >= {"id", "massive"}


def test_find_by_galaxy_id_flies_to_it_and_says_when_it_is_not_here(panel):
    server, scene = panel
    state, ctrl = server.state, server.controller
    _, galaxies = scene.active_model.loader.get(scene.current_snap)
    state.find_preset = "id"
    state.flush()
    assert state.find_results == []
    wanted = int(galaxies.galaxy_id[1])
    state.find_id = str(wanted)
    ctrl.find_id_go()
    state.flush()
    assert state.nav_gal_idx == ctrl.galaxy_row_for_id(wanted)
    row = state.nav_gal_idx
    state.find_id = "999999999999"
    ctrl.find_id_go()
    assert "999999999999" in state.find_note
    state.find_id = "not a number"
    ctrl.find_id_go()
    assert state.nav_gal_idx == row


def test_haloes_go_by_their_simulation_index(monkeypatch):
    from types import SimpleNamespace

    from visage.utils import group_info

    gal = SimpleNamespace(gal_type=np.array([1, 0, 0]))
    monkeypatch.setattr(
        group_info, "halo_ids", lambda _: np.array([9, 9, 123456])
    )
    assert group_info.central_of_halo(gal, 9) == 1
    assert group_info.central_of_halo(gal, 7) is None
    assert group_info.halo_label(gal, 2, 40) == "123456"
    assert group_info.halo_label(gal, 0, 40) == "row 40"
    monkeypatch.setattr(group_info, "halo_ids", lambda _: None)
    assert group_info.halo_label(gal, 2, 40) == "row 40"


def test_links_stay_when_the_indicators_are_hidden(panel):
    _, scene = panel
    marker = scene.camera.marker
    marker.set_target((1.0, 1.0, 1.0))
    marker.set_links([(2.0, 1.0, 1.0)], (1.0, 1.0, 1.0))
    marker.set_enabled(False)
    assert marker._actors["links"].GetMapper().GetInput().GetNumberOfLines()
    assert (
        not marker._actors["target"].GetMapper().GetInput().GetNumberOfLines()
    )
    marker.set_links(None)
    marker.set_enabled(True)


def test_the_card_dropping_to_the_galaxy_leaves_a_track_alone(panel):
    server, _ = panel
    state = server.state
    state.track_kind = "halo"
    state.track_ready = True
    state.flush()
    state.sel_kind = "galaxy"  # the halo isn't found at this snapshot
    state.flush()
    assert state.track_kind == "halo"
    state.track_ready = False
    state.flush()


def test_the_card_choosing_the_halo_sets_what_a_track_follows(panel):
    server, _ = panel
    state = server.state
    state.track_kind = "galaxy"
    state.flush()
    state.sel_kind = "halo"
    state.flush()
    assert state.track_kind == "halo"
    state.track_kind = "galaxy"
    state.flush()


def _view(scene, state):
    cam = scene.plotter.camera
    return (
        tuple(cam.position),
        tuple(cam.focal_point),
        state.focus_active,
        state.isolate_active,
    )


def test_the_cards_buttons_leave_the_view_alone(panel):
    server, scene = panel
    state, ctrl = server.state, server.controller
    state.nav_gal_idx = 6
    state.flush()
    ctrl.toggle_isolate()
    scene.plotter.camera.position = (40.0, 41.0, 42.0)
    before = _view(scene, state)
    assert state.isolate_active
    ctrl.sel_clear_marker()
    state.flush()
    ctrl.track_refresh()
    assert _view(scene, state) == before
    ctrl.sel_clear_marker()
    state.track_kind = "halo"
    state.flush()
    ctrl.track_refresh()
    assert _view(scene, state) == before
    state.track_kind = "galaxy"
    state.flush()
    ctrl.track_refresh()
    ctrl.toggle_isolate()


def test_a_zoom_only_moves_the_view_from_the_track_panel(panel):
    server, scene = panel
    state, ctrl = server.state, server.controller
    state.nav_gal_idx = 6
    state.nav_active_tab = "layers"
    state.flush()
    before = _view(scene, state)
    state.track_zoom = 10
    state.flush()
    ctrl.track_refresh()
    assert _view(scene, state) == before
    state.nav_active_tab = "track"
    state.track_zoom = 5
    state.flush()
    ctrl.track_refresh()
    assert _view(scene, state) != before
    state.track_zoom = 3
    state.flush()
    ctrl.track_refresh()


def test_isolates_stars_are_drawn_behind_everything(panel):
    _, scene = panel
    camera = scene.camera
    camera.add_sparkles((1.0, 1.0, 1.0), 2.0, n_stars=50)
    props = scene.plotter.renderer.GetViewProps()
    assert props.GetItemAsObject(0) in camera._sparkle_actors
    assert props.GetNumberOfItems() > 1
    camera.clear_sparkles()


def test_isolates_stars_are_hidden_not_darkened(panel):
    _, scene = panel
    camera = scene.camera
    cam = np.asarray(scene.plotter.camera.position, dtype=float)
    focal = np.asarray(scene.plotter.camera.focal_point, dtype=float)
    camera.add_sparkles(focal, 2.0, n_stars=5000, extent=1.0)
    st = camera._sparkle_state
    cloud = st["cloud"]
    drawn = cloud.verts.reshape(-1, 2)[:, 1]
    # Every drawn star is bright enough to add light, never a dark dot.
    assert cloud.point_data["rgb"][drawn].max(axis=1).min() >= 30
    # Toward the object the stars are gone rather than dimmed.
    axis = (focal - cam) / np.linalg.norm(focal - cam)
    assert ((st["dirs"][drawn] * axis).sum(axis=1) < np.cos(0.01)).all()
    assert 0 < len(drawn) < 5000
    camera.clear_sparkles()


def test_a_track_can_be_isolated(panel):
    """With Isolate, each frame keeps only what is followed: the galaxy,
    or with the whole halo its group."""
    server, scene = panel
    ctrl = server.controller
    _group(scene, [2, 4], central=4)
    _, galaxies = scene.active_model.loader.get(scene.current_snap)
    galaxies.galaxy_id[:] = np.arange(1000, 1000 + galaxies.count)
    galaxies.central_id[[2, 4]] = galaxies.galaxy_id[4]
    snap = int(scene.current_snap)
    gid = int(galaxies.galaxy_id[2])
    path = {snap: gid}
    centres = {snap: galaxies.positions[2] + scene.active_model.offset}
    ctrl.track_shower(path, {}, centres, False, False, False, True)(snap)
    kept = scene._focus_region["galaxy_indices"]
    assert list(kept) == [2]
    ctrl.track_shower(path, {}, centres, True, False, False, True)(snap)
    kept = scene._focus_region["galaxy_indices"]
    assert sorted(kept) == [2, 4]


def test_console_history_shows_the_command(panel):
    """Both Console templates print entry.cmd: the history must use it."""
    import asyncio

    server, _ = panel
    st, ctrl = server.state, server.controller
    ctrl.console_mode_sage()
    st.console_input = "snap 1"
    asyncio.run(ctrl.console_submit())
    entry = st.console_history[-1]
    assert entry["cmd"].endswith("snap 1")
