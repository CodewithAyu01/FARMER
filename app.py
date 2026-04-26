# This module exposes the core functions and maps for the crop recommender.
# It's a thin wrapper around ``front.py`` so that other scripts (like Back.py)
# can import a stable API without worrying about CLI-specific code.

from front import train_crop_model, soil_map, season_map, predict_top_crops

# ``front.py`` already defines ``main``; if you need to use it directly you can
# import it as well. We don't want to run any code on import, hence the small
# wrapper.  

__all__ = [
    "train_crop_model",
    "soil_map",
    "season_map",
    "predict_top_crops",
    "main",
]
