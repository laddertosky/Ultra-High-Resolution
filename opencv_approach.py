import argparse
import glob
import logging
import os

import cv2

from opencv_adapter import OpenCV_Stitcher
from strategy import RecursiveStrategy
from utils import display, preprocess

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
        "-b", "--batch_size", action="store", default=20,
        help="batch size in each stiching process",
        type=int
    )
    parser.add_argument(
        "-c", "--crop", action="store", default=1.0,
        help="use only the cropped range to stitch",
        type=float
    )
    return parser.parse_args()

def main():
    args = prepare_args()
    logging.basicConfig(format=LOG_FORMAT, level=logging.DEBUG)
    logging.info(f"{args = }")
    stitcher = OpenCV_Stitcher(cv2.STITCHER_SCANS)

    stitched_by_video = []
    for filename in os.listdir(args.directory):
        if not filename.endswith(".mp4"):
            continue

        video_path = os.path.join(args.directory, filename)
        capture = cv2.VideoCapture(video_path)
        logging.info(f"Resolution of {video_path} is {int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))} x {int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}.")

        helper = RecursiveStrategy(filename, stitcher, args.batch_size)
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

    stitcher = OpenCV_Stitcher(cv2.Stitcher_PANORAMA)
    if len(stitched_by_video) > 1:
        # workaround for Stitcher_ERR_NEED_MORE_IMGS
        while len(stitched_by_video) < 4:
            stitched_by_video.append(stitched_by_video[-1])

        try:
            logging.info(f"Start stitching for final result with : {len(stitched_by_video)}")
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
