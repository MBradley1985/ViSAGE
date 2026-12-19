"""Filter curves: FSPS's, and those ViSAGE ships itself."""

from __future__ import annotations


def test_bundled_kids_filters():
    """KiDS (VST OmegaCAM) ugri ship with ViSAGE: FSPS doesn't have them,
    and GAMA DR4 selects on KiDS r."""
    import numpy as np

    from visage.sed import filters

    assert filters.survey_bands(["KIDS"]) == (
        "kids_u",
        "kids_g",
        "kids_r",
        "kids_i",
    )
    for band in ("kids_u", "kids_g", "kids_r", "kids_i"):
        wave, trans = filters.filter_transmission(band)
        assert len(wave) > 20 and np.all(np.diff(wave) > 0)
        assert trans.max() > 0.3 and trans.min() >= 0.0
        mean = np.trapezoid(wave * trans, wave) / np.trapezoid(trans, wave)
        assert abs(mean - filters.EFFECTIVE_WAVELENGTH_A[band]) < 1.0
    assert filters.band_label("kids_r") == "KiDS r"
