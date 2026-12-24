"""Full-image RGB standard deviation without a full-sized float64 temporary."""
import cv2
import numpy as np


def image_std_rgb(image):
    mean,std=cv2.meanStdDev(image)
    # Total variance = mean within-channel variance + variance of channel means.
    return float(np.sqrt(np.mean(std.ravel()**2)+np.var(mean.ravel())))
