"""CellGemma (google/cellgemma-e4b, Gemma-4 E4B) single-cell perturbation prediction on one Tenstorrent Blackhole p150a."""

__version__ = "0.1.1"
PACKAGE_REPO = "1c99/cellgemma-p150"


def __getattr__(name):
    if name in ("CellGemma", "Prediction"):
        from tt_cellgemma import api

        return getattr(api, name)
    raise AttributeError(name)
