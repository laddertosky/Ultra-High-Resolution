import logging
from typing import List

import cv2
import numpy as np

from utils import display


class LinearStrategy:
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

class RecursiveStrategy:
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

                # self.stitcher.setPanoConfidenceThresh(1.2-level*0.1)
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
            # self.stitcher.setPanoConfidenceThresh(1.2)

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
