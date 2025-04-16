import argparse
import logging
import os
from typing import List, Sequence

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
        "-s", "--subsample", action="store", default=1,
        help="subsample to pick every n frame",
        type=int
    )
    parser.add_argument(
        "-b", "--batch_size", action="store", default=5,
        help="batch size in each stiching process",
        type=int
    )
    return parser.parse_args()

def load_videos(folder, subsample = 1):
    video_frames = {}
    for dirpath, _, filenames in os.walk(folder):
        if folder != dirpath:
            continue

        for filename in sorted(filenames):
            if not filename.endswith(".mp4"):
                continue
            
            video_path = os.path.join(dirpath, filename)
            capture = cv2.VideoCapture(video_path)
            logging.info(f"Resolution of {video_path} is {int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))} x {int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}.")

            frames = []
            count = 0
            while True:
                ret, frame = capture.read()
                if not ret:
                    break
                count += 1
                if count % subsample != 0:
                    continue

                frames.append(frame)

            if frames:
                video_frames[filename] = frames
                logging.info(f"{video_path} is loaded, {count} frames are found, {len(frames)} are loaded.")

            capture.release()

    return video_frames

class RecursiveStitcher:
    def __init__(self, filename, stitcher, batch_size):
        if batch_size < 1:
            logging.error(f"Invalid {batch_size = }")
            exit(1)

        self.filename = filename
        self.stitcher = stitcher
        self.batch_size = batch_size
        self.frame_list: List[Sequence[cv2.typing.MatLike]] = []
        self.frame_index: List[Sequence[int]] = [] # only for debug purpose
        self.index = 0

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
            if len(self.frame_list[level]) == self.batch_size:
                end = self.frame_index[level][-1] + np.power(self.batch_size, level) - 1
                logging.info(f"Stitching image {self.filename} at index {self.frame_index[level][0]}-{end}, {level = }")
                status, pano = self.stitcher.stitch(self.frame_list[level])

                if status != cv2.Stitcher_OK:
                    logging.warning(f"Stitching failed for {end = } at {level = }. {status = }")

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
        for level, frames in enumerate(reversed(self.frame_list)):
            remaining_frame_in_order.extend(reversed(frames))
            remaining_index.extend(reversed(self.frame_index[level]))
        logging.debug(f"{self.frame_index = }")
        logging.debug(f"{remaining_index = }")

        status, pano = self.stitcher.stitch(remaining_frame_in_order)

        if status != cv2.Stitcher_OK:
            logging.warning(f"Stitching failed for final image of {self.filename}. {status = }")

        return pano

def main():
    args = prepare_args()
    logging.basicConfig(format=LOG_FORMAT, level=logging.DEBUG)
    stitcher = cv2.Stitcher.create(cv2.STITCHER_PANORAMA)

    stitched_by_video = []
    for dirpath, _, filenames in os.walk(args.directory):
        if args.directory != dirpath:
            continue

        for filename in sorted(filenames):
            if not filename.endswith(".mp4"):
                continue
            
            video_path = os.path.join(dirpath, filename)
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

                helper.add_frame(frame)

            stitched_by_video.append(helper.get_final())

    pano = stitched_by_video[0]
    if len(stitched_by_video) > 1:
        status, pano = stitcher.stitch(stitched_by_video)
        if status != cv2.Stitcher_OK:
            logging.warning(f"Stitching failed for the final. {status = }")

    output_name = f"{args.output}"

    cv2.imwrite(output_name, pano)

main()
