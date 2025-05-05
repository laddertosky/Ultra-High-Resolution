import cv2
import numpy as np


def display(frame, name, wait = 100):
    h, w = frame.shape[:2]
    small_w = 1280
    small_h = int(small_w * h / w)
    small = cv2.resize(frame, (small_w, small_h)).astype(np.uint8)
    cv2.imshow(name, small)

    if cv2.waitKey(wait) & 0xFF == 27: # ESC to exit
        exit(1)


def preprocess(frame: cv2.typing.MatLike, crop_ratio: float = 1.0) -> cv2.typing.MatLike:
    frame = crop(frame, crop_ratio) # maybe we can remove some outside portion which usually distorted by lens.
    # frame = cv2.blur(frame, (3,3)) # maybe we can prevent some moire pattern 

    return frame

def crop(frame: cv2.typing.MatLike, ratio: float = 1.0) -> cv2.typing.MatLike:
    if ratio == 1.0:
        return frame

    h, w = frame.shape[:2]
    w_left = int(w * (1.0 - ratio) / 2)
    w_right = w - w_left
    h_top = int(h * (1.0 - ratio) / 2)
    h_bottom = h - h_top

    return frame[h_top:h_bottom, w_left:w_right]
