import logging

import cv2
import numpy as np
import stitching
from stitching.stitching_error import StitchingError

Status_Unknown = 9

class OpenCV_Stitcher:
    default_settings = {
        "compensator": "gain_blocks",
        "confidence_threshold": 1.2,
        "try_use_gpu": cv2.cuda.getCudaEnabledDeviceCount() > 0,
        "finder": "gc_color",
        "crop": False,
        "blend_strength": 10,
    }

    panorama_settings = {
        "estimator": "homography",
        "wave_correct_kind": "horiz",
        "matcher_type": "homography",
        "adjuster": "ray",
        "warper_type": "spherical",
    }

    scans_settings = {
        "estimator": "affine",
        "wave_correct_kind": "no",
        "matcher_type": "affine",
        "adjuster": "affine",
        "warper_type": "affine",
    }

    def __init__(self, mode, **kwargs):
        self.settings = self.default_settings.copy()
        mode_settings = self.panorama_settings.copy() if mode == cv2.Stitcher_PANORAMA else self.scans_settings.copy()
        self.settings.update(mode_settings)
        self.settings.update(kwargs)

        self.stitcher = MaskedStitcher(**self.settings)

    def stitch(self, images) -> tuple[int, cv2.typing.MatLike]:
        try:
            pano = self.stitcher.stitch(images)
            if pano is None:
                return Status_Unknown, np.zeros_like(images[0])
            return cv2.Stitcher_OK, pano
        except StitchingError as e:
            if e.__str__().startswith("No match exceeds the given confidence threshold."):
                return cv2.Stitcher_ERR_NEED_MORE_IMGS, np.zeros_like(images[0])
            elif e.__str__().startswith("Homography estimation failed."):
                return cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL, np.zeros_like(images[0])
            elif e.__str__().startswith("Camera parameters adjusting failed."):
                return cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL, np.zeros_like(images[0])
            else:
                logging.warning(f"stitch failed, {e = }")
                return Status_Unknown, np.zeros_like(images[0])

        except Exception as e:
            logging.warning(f"stitch failed, {e = }")
            import traceback
            traceback.print_exc()
            return Status_Unknown, np.zeros_like(images[0])

    def setPanoConfidenceThresh(self, confidence_threshold):
        self.stitcher.subsetter.confidence_threshold = confidence_threshold
        self.stitcher.camera_adjuster = confidence_threshold

class MaskedStitcher(stitching.Stitcher):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def estimate_exposure_errors(self, corners, imgs, masks):
        # Prevent the sharp edges from previous stitched images impact the exposure compensator
        for index in range(len(imgs)):
            masks[index][imgs[index][:,:,0] == 0] = 0
        super().estimate_exposure_errors(corners, imgs, masks)
