import argparse
import logging
import os

import cv2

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

def main():
    args = prepare_args()
    logging.basicConfig(format=LOG_FORMAT, level=logging.DEBUG)
    video_frames = load_videos(args.directory, args.subsample)
    stitcher = cv2.Stitcher.create(cv2.STITCHER_PANORAMA)

    for filename, video_frame in video_frames.items():
        logging.info(f"Start stitching for {filename}")
        status, pano = stitcher.stitch(video_frame)
        if status != cv2.Stitcher_OK:
            logging.warning(f"Stitching failed for {filename}. {status}")
            continue

        output_name = f"{filename}-{args.output}"
        cv2.imwrite(output_name, pano)
        logging.info(f"Generate the stitched output to {output_name}.")

main()
