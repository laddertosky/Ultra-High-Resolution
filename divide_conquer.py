import argparse
import glob
import logging
import os
from typing import List

import cv2
import numpy as np

LOG_FORMAT = "[%(asctime)s] [%(levelname)-7s] %(filename)s:%(lineno)d: %(message)s"

def prepare_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-d", "--directory" , action="store", default=os.path.curdir,
        help="Folder path including videos, default is current directory. ", 
        type=str
    )
    parser.add_argument(
        "-o", "--output", action="store", default="stitch.jpg",
        help="Output image name, the default is stitch.jpg",
        type=str
    )
    parser.add_argument(
        "-s", "--subsample", action="store", default=3,
        help="subsample to pick every n frame",
        type=int
    )
    parser.add_argument(
        "-b", "--batch_size", action="store", default=8,
        help="batch size in each stiching process",
        type=int
    )
    parser.add_argument(
        "-c", "--crop", action="store", default=1.0,
        help="use only the cropped range to stitch",
        type=float
    )
    return parser.parse_args()

def display(frame, name, wait = 100):
    h, w = frame.shape[:2]
    small_w = 720
    small_h = int(small_w * h / w)
    small = cv2.resize(frame, (small_w, small_h)).astype(np.uint8)
    cv2.imshow(name, small)

    if cv2.waitKey(wait) & 0xFF == 27: # ESC to exit
        exit(1)

class LinearStitcher:
    def __init__(self, filename, stitcher):
        self.filename = filename
        self.stitcher = stitcher
        self.last_frame = None
        self.index = 0
        logging.info("Using linear strategy")

    def add_frame(self, frame: cv2.typing.MatLike):
        self.index += 1
        if self.last_frame is None:
            self.last_frame = frame
            return

        try:
            status, pano = self.stitcher.stitch([self.last_frame, frame])
            if status != cv2.Stitcher_OK:
                logging.warning(f"Stitching failed for {self.index-1}. {status = }")
                return

            intermediate_file = f"{self.filename}_{self.index-1}.jpg"
            cv2.imwrite(intermediate_file, pano)
            display(pano, self.filename)

            logging.info(f"Stitching completed for {self.index-1}.")
            self.last_frame = pano
        except Exception as e:
            logging.warning(f"Runtime error during stitching: {e}")

    def get_final(self):
        return [self.last_frame]

class RecursiveStitcher:
    def __init__(self, filename, stitcher, batch_size):
        if batch_size < 1:
            logging.error(f"Invalid {batch_size = }")
            exit(1)

        self.filename = filename
        self.stitcher = stitcher
        self.batch_size = batch_size
        self.frame_list: List[List[cv2.typing.MatLike]] = []
        self.frame_index: List[List[int]] = [] # only for debug purpose
        self.index = 0
        logging.info("Using divide and conquer strategy")

    def add_frame(self, frame: cv2.typing.MatLike):
        '''
            suppose the batch_size is 4, we might have self.frame_index like below
            [36 37 38]
            [32]
            [0 16]
        '''
        def add_level(frame, raw_index, level):
            while len(self.frame_list) <= level:
                self.frame_list.append([])
                self.frame_index.append([])

            self.frame_list[level].append(frame)
            self.frame_index[level].append(raw_index)
            if len(self.frame_list[level]) >= self.batch_size:
                start = self.frame_index[level][0]
                end = self.frame_index[level][-1] + np.power(self.batch_size, level) - 1
                logging.info(f"Stitching image {self.filename} at index {start}-{end}, {level = }")

                self.stitcher.setPanoConfidenceThresh(1.2-level*0.1)
                try:
                    status, pano = self.stitcher.stitch(self.frame_list[level])
                    if status != cv2.Stitcher_OK:
                        logging.warning(f"Stitching failed for {end = } at {level = }. {status = }")
                        self.frame_list[level].pop()
                        self.frame_index[level].pop()
                        return
                except Exception as e:
                    logging.warning(f"Runtime error during stitching: {e}")
                    return

                intermediate_file = f"{self.filename}_{start}-{end}_level{level}.jpg"
                cv2.imwrite(intermediate_file, pano)
                display(pano, self.filename)

                first_index = self.frame_index[level][0]
                self.frame_list[level] = [] # To throw away those garbage from memory
                self.frame_index[level] = []

                add_level(pano, first_index, level+1)

        add_level(frame, self.index, 0)
        self.index += 1

    def get_final(self):
        logging.info(f"Generating result for {self.filename}")
        remaining_frame_in_order = []
        remaining_index = []
        for level in range(len(self.frame_list)-1, -1, -1):
            remaining_frame_in_order.extend(self.frame_list[level])
            remaining_index.extend(self.frame_index[level])

        logging.debug(f"{self.frame_index = }")
        logging.debug(f"{remaining_index = }")

        if len(remaining_frame_in_order) >= min(3, self.batch_size):
            self.stitcher.setPanoConfidenceThresh(1.2)

            while len(remaining_frame_in_order) >= self.batch_size:
                try:
                    status, pano = self.stitcher.stitch(remaining_frame_in_order[-self.batch_size:])

                    if status == cv2.Stitcher_ERR_NEED_MORE_IMGS:
                        logging.info(f"Stitching failed for final image of {self.filename}. Need more images, export all remaining frames to be merged with other video.")
                        return remaining_frame_in_order
                    
                    if status == cv2.Stitcher_OK:
                        remaining_frame_in_order = remaining_frame_in_order[:-self.batch_size]
                        remaining_frame_in_order.append(pano)
                    else:
                        logging.warning(f"Stitching failed for final image of {self.filename}, {status = }, skip the last one if possible.")
                        remaining_frame_in_order.pop()

                except Exception as e:
                    # WARN: sometimes, knnmatch will throw error, the following approach might or might not solve the problem
                    logging.warning(f"Get final with runtime error: {e}, try to remove the last images and try again.")
                    remaining_frame_in_order.pop()

        cv2.imwrite(f"whole_{self.filename}.jpg", remaining_frame_in_order[0])
        display(remaining_frame_in_order[0], self.filename)

        return remaining_frame_in_order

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

def main():
    args = prepare_args()
    logging.basicConfig(format=LOG_FORMAT, level=logging.DEBUG)
    logging.info(f"{args = }")
    stitcher = cv2.Stitcher.create(cv2.STITCHER_SCANS)
    stitcher.setRegistrationResol(10)

    stitched_by_video = []
    for filename in glob.iglob("*.mp4", root_dir=args.directory, recursive=False):
        video_path = os.path.join(args.directory, filename)
        capture = cv2.VideoCapture(video_path)
        logging.info(f"Resolution of {video_path} is {int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))} x {int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}.")

        helper = RecursiveStitcher(filename, stitcher, args.batch_size)
        logging.info(f"Start stitching for {filename}")

        index = 0
        while True:
            ret, frame = capture.read()
            if not ret:
                break

            index += 1
            if index % args.subsample != 0:
                continue

            frame = preprocess(frame, args.crop)
            helper.add_frame(frame)

        stitched_by_video.extend(helper.get_final())

    if not stitched_by_video:
        return

    pano = stitched_by_video[0]
    stitcher = cv2.Stitcher.create(cv2.STITCHER_PANORAMA)
    if len(stitched_by_video) > 1:
        # workaround for Stitcher_ERR_NEED_MORE_IMGS
        while len(stitched_by_video) < 4:
            stitched_by_video.append(stitched_by_video[-1])

        try:
            status, pano = stitcher.stitch(stitched_by_video)
            if status != cv2.Stitcher_OK:
                logging.warning(f"Stitching failed for the final. {status = }")
                return
        except Exception as e:
            logging.warning(f"Runtime error during the final round: {e}")
            return

    output_name = f"b{args.batch_size}_s{args.subsample}_crop{args.crop}_{args.output}"
    if not output_name.endswith(".jpg"):
        output_name += ".jpg"

    cv2.imwrite(output_name, pano)
    cv2.namedWindow("final", cv2.WINDOW_NORMAL)
    display(pano, "final", 0)
    logging.info(f"Final output is saved as {output_name}.")

if __name__ == "__main__":
    main()
