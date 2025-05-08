import argparse
import glob
import logging
import os

import cv2

from strategy import LinearStrategy, RecursiveStrategy
from udis2_adapter import Status_OK, UDIS_Stitcher
from utils import display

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
        "-s", "--subsample", action="store", default=15,
        help="Subsample to pick every n frame",
        type=int
    )
    parser.add_argument(
        "-w", "--warp_model_path", action="store", default=os.path.join(os.path.curdir, "UDIS2/Warp/model/epoch080_model.pth"),
        help="Path to warp model",
        type=str
    )
    parser.add_argument(
        "-p", "--composition_model_path", action="store", default=os.path.join(os.path.curdir, "UDIS2/Composition/model/epoch050_model.pth"),
        help="Path to composition model",
        type=str
    )
    parser.add_argument(
        "-m", "--max_iter", action="store", default=50,
        help="Max warping finetune iteration",
        type=int
    )
    parser.add_argument(
        "-c", "--crop", action="store", default=1.0,
        help="Use only the cropped range to stitch",
        type=float
    )
    parser.add_argument(
        "-l", "--loss_threshold", action="store", default=0.05,
        help="The maximum acceptable warping model threshold",
        type=float
    )
    parser.add_argument(
        "-a", "--apply_perturbation", action="store_true",
        help="Whether to apply warp perturbation on target image to stitch",
    )
    parser.add_argument(
        "-t", "--strategy", action="store", default=1,
        help="Use 1 for divide_conquer stitching, otherwise, use linear approach",
        type=int
    )
    return parser.parse_args()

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
    stitcher = UDIS_Stitcher(args.warp_model_path, args.composition_model_path, args.max_iter, args.loss_threshold, args.apply_perturbation)

    stitched_by_video = []

    for filename in os.listdir(args.directory):
        if not filename.endswith(".mp4"):
            continue

        video_path = os.path.join(args.directory, filename)
        capture = cv2.VideoCapture(video_path)
        logging.info(f"Resolution of {video_path} is {int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))} x {int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}.")

        helper = RecursiveStrategy(filename, stitcher, 2) if args.strategy == 1 else LinearStrategy(filename, stitcher) 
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
        logging.error(f"Nothing is generated. Execution failed. {len(stitched_by_video)}")
        return

    while len(stitched_by_video) > 1:
        try:
            status, last = stitcher.stitch(stitched_by_video[-2:])
            if status != Status_OK:
                logging.warning(f"Stitching failed for the final. {status = }, skip the last one and try again if possible")
                stitched_by_video.pop()
                continue

            stitched_by_video = stitched_by_video[:-2]
            stitched_by_video.append(last)
        except Exception as e:
            logging.warning(f"Runtime error during the final round: {e}")
            return

    output_name = f"b2_s{args.subsample}_crop{args.crop}_maxiter{args.max_iter}_lossthres{args.loss_threshold}_{'recursive' if args.strategy == 1 else 'linear'}_{args.output}"
    if not output_name.endswith(".jpg"):
        output_name += ".jpg"

    cv2.imwrite(output_name, stitched_by_video[0])
    cv2.namedWindow("final", cv2.WINDOW_NORMAL)
    display(stitched_by_video[0], "final", 0)
    logging.info(f"Final output is saved as {output_name}.")

if __name__ == "__main__":
    main()

