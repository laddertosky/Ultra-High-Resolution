# video2img
Large-Scale Ultra-High-Resolution Images from Videos

# Summary
In this repository, we provide two approaches to stitch images from videos. 

The first one is based on the Stitcher class in [OpenCV library](https://docs.opencv.org/4.x/d8/d19/tutorial_stitcher.html). It is based on feature matching, homography transformation and seam cutting. It can support multiple images stitching. However, if we directly apply the input images from videos, it will easily run out of memory or run forever. We propose a divide and conquer solution to stitch multiple images in a smaller batch and then recursively create a larger image, see [RecursiveStrategy](./strategy.py) for details. We can only keep the intermediate stitched images instead of all videos frames to save memory usage. On the other hand, we reduce the overall time complexity by batch-wise stitching. Notice that OpenCV approach cannot handle the parallax effect of the input images.

The second one is based on a paper published in 2023: [Parallax-Tolerant Unsupervised Deep Image Stitching](https://arxiv.org/pdf/2302.08207) and [their github repository](https://github.com/nie-lang/UDIS2). Their contribution is to generate a high-quality parallax-tolerant stitching result with unsupervised deep neural network. Because their source code only supports 2 images stitching, we have tried linear strategy (hold a growing base image and then stitches with the incoming frames one by one, see [LinearStrategy](./baseline.py) for details) and the above mentioned divide and conquer strategy. The result shows that the linear strategy only works for first few images and the quality drastically drops due to error propagation. The divide and conquer strategy suffers less from the error propagation but still creates obvious artifacts when stitched at higher recursive level.

Note: 
This project includes code originally licensed under the MIT License. We have made modifications to the original source code and included the modified version in the [UDIS2](./UDIS2/) directory of this repository. In accordance with the MIT License requirements, the original copyright notice and license text have been retained alongside our modifications.

# Usage
## Environment setup
```sh
pip install -r ./requirements.txt
```

## OpenCV approach
To stitch images based on the opencv approach, use the following command: 
```sh
python3 ./opencv_approach.py -d <videos' directory>
```

We will use all .mp4 files in the provided directory.

## Neural Network Approach
There are two major steps in this approach: Warp, Composition, and each step has its own network. The author provides their pretrained model for [Warp](https://github.com/nie-lang/UDIS2/blob/main/Warp/readme.md) and [Composition](https://github.com/nie-lang/UDIS2/blob/main/Composition/readme.md).
However, we have modified the network architecture reduce the runtime GPU VRAM usage, here is the pretrained model for [Warp](https://drive.google.com/file/d/1fHfn9CJnNj2Z1v7wX5q8MPokZ1zEuLHY/view?usp=drive_link) and [Composition](https://drive.google.com/file/d/1WtbDNtNBg7xxnZwIALrvaD0ijCGs4wma/view?usp=drive_link).

The default model path for Warp is `./UDIS2/Warp/model/`, and for Composition is `./UDIS2/Composition/model/`

When the models are ready, use the following command:
```sh
python3 ./nn_approach.py -d <videos' directory>
```
We will use all .mp4 files in the provided directory.
