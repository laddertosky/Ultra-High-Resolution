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
        "-o", "--output_prefix", action="store", default="sample",
        help="Output video name prefix",
        type=str
    )
    parser.add_argument(
        "--count", action="store", default=1,
        help="Number of samples to create",
        type=int
    )
    parser.add_argument(
        "--scale", action="store", default=1.0,
        help="Input image will be scaled before making sample",
        type=float
    )
    return parser.parse_args()


class PathDrawer:
    def __init__(self, image: cv2.typing.MatLike, input_filename: str, output_prefix: str, sample_count: int, scale: float):
        self.points = []
        self.drawing = False
        self.image = image
        self.input_filename = input_filename
        self.output_prefix = output_prefix
        self.sample_count = sample_count
        self.scale = scale

    def let_user_draw_path(self):
        self.points = []

        def draw_callback(event, x, y, flags, index):
            if event == cv2.EVENT_LBUTTONDOWN and len(self.points) == index:
                self.drawing = True
                self.points.append([(x/w, y/h)])
                cv2.circle(thumbnail, (x, y), 5, (0, 0, 255), -1)

            elif event == cv2.EVENT_MOUSEMOVE and len(self.points) == index+1:
                if self.drawing:
                    last_x, last_y = self.points[-1][-1]
                    split = 4
                    for pos in range(split):
                        self.points[-1].append((last_x + (x/w - last_x)/split * (1+pos), last_y + (y/h - last_y)/split * (1+pos)))

                    cv2.line(thumbnail, (int(last_x*w), int(last_y*h)), (x, y), (0, 0, 255), 2, -1)
                    cv2.circle(thumbnail, (x, y), 5, (0, 0, 255), -1)
                    cv2.imshow(window, thumbnail)

            elif event == cv2.EVENT_LBUTTONUP and len(self.points) == index+1:
                self.drawing = False
                self.points[-1].append((x/w, y/h))

        w = 1280
        h = 720

        for index in range(self.sample_count):
            thumbnail = cv2.resize(self.image, (w, h))

            window = f"Draw path {index+1} for sample video and press any key to proceed"
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
            cv2.imshow(window, thumbnail)
            cv2.setMouseCallback(window, draw_callback, index)
            cv2.waitKey(0)

            thumbnail_filename = f"{self.output_prefix}_path{index+1}.jpg"

            cv2.imwrite(thumbnail_filename, thumbnail)
            logging.info(f"Path {index+1} is saved as {thumbnail_filename}.")

    def make_sample(self):
        fps = 30.0
        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        w = 1920
        h = 1080
        raw_h, raw_w = self.image.shape[:2]

        if h > raw_h or w > raw_w:
            logging.warning(f"Invalid image size and sample width = {w} or height = {h}, input size = {raw_w} x {raw_h}.")
            return

        for index in range(self.sample_count):
            output_filename = f"{self.output_prefix}_video{index+1}.mp4"
            out = cv2.VideoWriter(output_filename, fourcc, fps, (w, h))

            rng = np.random.default_rng()
            orientation = rng.integers(-3, 3)

            for relative_x, relative_y in self.points[index]:
                orientation += (rng.random() - 0.5) / 2
                orientation = np.clip(orientation, -5, 5)

                real_x = relative_x * raw_w
                real_y = relative_y * raw_h

                # handle out of bound
                real_x = np.clip(real_x, w // 2, raw_w - w // 2)
                real_y = np.clip(real_y, h // 2, raw_h - h // 2)

                affine_matrix = cv2.getRotationMatrix2D((real_x, real_y), orientation, self.scale)
                m31 = (rng.random() - 0.5) / 3e6
                m32 = (rng.random() - 0.5) / 3e6
                matrix = np.vstack([affine_matrix, [m31, m32, 1]]) # add small perspective warping

                rotated = cv2.warpPerspective(self.image, matrix, (raw_w, raw_h))
                frame = rotated[int(real_y) - h//2:int(real_y) + h//2, int(real_x) - w//2:int(real_x) + w//2]

                # thumbnail = cv2.resize(frame, (w//3, h//3))
                # cv2.imshow(f"thumbnail_{index+1}", thumbnail)
                # cv2.imwrite(f"thumbnail_{index+1}.jpg", frame)
                # cv2.waitKey(0)

                out.write(frame)

            out.release()
            logging.info(f"Sample {index+1} for {self.input_filename} is saved as {output_filename}, containing {len(self.points[index])} frames.")

def main():
    args = prepare_args()
    logging.basicConfig(format=LOG_FORMAT, level=logging.DEBUG)
    logging.info(f"{args = }")

    if not os.path.exists(args.input):
        logging.warning(f"{args.input} is not found, exit.")
        return

    image = cv2.imread(args.input)
    drawer = PathDrawer(image, args.input, args.output_prefix, args.count, args.scale)
    drawer.let_user_draw_path()
    drawer.make_sample()

main()
