import argparse
import logging
import os

import cv2
import numpy as np

LOG_FORMAT = "[%(asctime)s] [%(levelname)-7s] %(filename)s:%(lineno)d: %(message)s"

def prepare_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i", "--input" , action="store", required=True,
        help="Path to the input image", 
        type=str
    )
    parser.add_argument(
        "-o", "--output", action="store", default="sample.mp4",
        help="Output video name",
        type=str
    )
    parser.add_argument(
        "-l", "--length", action="store", default=5,
        help="Output video length (sec), 30 fps.",
        type=int
    )
    return parser.parse_args()


class PathDrawer:
    def __init__(self, image: cv2.typing.MatLike, filename: str):
        self.points = []
        self.drawing = False
        self.image = image
        self.filename = filename

    def let_user_draw_path(self):
        self.points = []

        def draw_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                self.drawing = True
                self.points = [(x/w, y/h)]
                cv2.circle(thumbnail, (x, y), 5, (0, 0, 255), -1)

            elif event == cv2.EVENT_MOUSEMOVE:
                if self.drawing:
                    last_x, last_y = self.points[-1]
                    self.points.append((x/w, y/h))
                    cv2.line(thumbnail, (int(last_x*w), int(last_y*h)), (x, y), (0, 0, 255), 5, -1)
                    cv2.imshow(window, thumbnail)

            elif event == cv2.EVENT_LBUTTONUP:
                self.drawing = False
                self.points.append((x/w, y/h))  # Final point

        w = 1280
        h = 720
        thumbnail = cv2.resize(self.image, (w, h))

        window = "canvas"
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(window, thumbnail)
        cv2.setMouseCallback("canvas", draw_callback)
        cv2.waitKey(0)

        logging.debug(f"{self.points = }")
        cv2.imwrite(f"{self.filename}_path.jpg", thumbnail)

    def make_sample(self, length: int):
        fps = 30.0
        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        # w = 3840
        # h = 2160
        w = 1920
        h = 1080
        raw_h, raw_w = self.image.shape[:2]

        if h > raw_h or w > raw_w:
            logging.warning(f"Invalid image size and sample width = {w} or height = {h}, input size = {raw_w} x {raw_h}.")
            return

        out = cv2.VideoWriter(self.filename, fourcc, fps, (w, h))

        rng = np.random.default_rng()
        orientation = rng.integers(-10, 10)

        for relative_x, relative_y in self.points:
            scale = 1.0
            orientation += rng.random()
            orientation = np.clip(orientation, -10, 10)

            real_x = relative_x * raw_w
            real_y = relative_y * raw_h

            matrix = cv2.getRotationMatrix2D((real_x*scale, real_y*scale), orientation, scale)
            rotated = cv2.warpAffine(self.image, matrix, (raw_w, raw_h))
            frame = rotated[int(real_y) - h//2:int(real_y) + h//2, int(real_x) - w//2:int(real_x) + w//2]

            thumbnail = cv2.resize(frame, (w//3, h//3))
            cv2.imshow("thumbnail", thumbnail)
            cv2.waitKey(0)

            out.write(frame)

        out.release()

def main():
    args = prepare_args()
    logging.basicConfig(format=LOG_FORMAT, level=logging.DEBUG)

    if not os.path.exists(args.input):
        logging.warning(f"{args.input} is not found, exit.")
        return

    image = cv2.imread(args.input)
    drawer = PathDrawer(image, args.output)
    drawer.let_user_draw_path()
    drawer.make_sample(args.length)
    # logging.info(f"Sample for {args.input} is made successfully as {args.output}.")

main()
