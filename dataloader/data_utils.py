import math

import numpy as np
from skimage.morphology import closing, disk
from h5py import File
from pathlib import Path

def scan_conversion(image, angle, base_point, interpolate=True):
    return coned_image


def interpolate_img(coned_image):
    return interp


def recieved_scan_conversion(image, rx_grid, rx_directions, stepsize):
    return coned_image


def recieved_inverse_scan_conversion(points_ji, rx_directions, rx_grid, stepsize, min_z, W):
    return np.array([c_all, l_all]).T  # shape (N, 2) with c and l coordinates


def channel_to_element(channel_data: np.ndarray, ch2el: np.ndarray) -> np.ndarray:
    """
     Convert channel data to element data using the channel-to-element mapping.
    """
    if channel_data.dtype != np.complex64:
        channel_data = (channel_data[..., 0].astype(np.float32) + 1j * channel_data[..., 1].astype(np.float32)).astype(np.complex64)
    
    element_data = np.zeros_like(channel_data, dtype=np.complex64)
    s_valid, shot_valid, el_valid = np.where(ch2el >= 0)
    new_el_idx = ch2el[s_valid, shot_valid, el_valid].astype(int)
    
    #original
    # element_data[s_valid, :, shot_valid, new_el_idx, :] = channel_data[s_valid, :, shot_valid, el_valid, :]
    # element_data[s_valid, :, shot_valid, new_el_idx] = channel_data[s_valid, :, shot_valid, el_valid]
    element_data[:, shot_valid, new_el_idx, :] = channel_data[:, shot_valid, el_valid, :] # i took only 1 stream out of 6.
    #prev
    # element_data[s_valid, shot_valid, new_el_idx, :] = channel_data[s_valid, shot_valid, el_valid, :]
    return element_data


def scale_points(points: np.ndarray, shape: tuple) -> np.ndarray:
    x = np.array(points[:, 0] * shape[1] / 100)
    y = np.array(points[:, 1] * shape[0] / 100)
    return np.stack([x, y]).T

def extract_image_data(fname: str | Path) -> dict:
    """
    Read .raw file and and get raw image numpy array
    Args:
        raw_path (str | Path): The file path to the raw data
    Returns:
        dict: raw data dictionary
    """
    assert Path(fname).suffix == ".raw", "Invalid file type. Expecting .raw file"
    f_raw = File(fname, "r")
    data = np.array(f_raw["MovieGroup1/AcqTissue/RawData/RawDataUnit"])
    frames, columns, length = data.shape
    angle = f_raw["/MovieGroup1/InfoBlocks/BInfo.uAngle"][0]
    zoom = f_raw["/MovieGroup1/ViewerTissue/zoom_factor"][0]
    program = f_raw["/MovieGroup1/InfoBlocks/BInfo.csUserProgram"][0].decode()
    start_depth = f_raw["/MovieGroup1/ViewerTissue/start_depth"][0]
    end_depth = f_raw["/MovieGroup1/ViewerTissue/end_depth"][0]
    base_point = length * start_depth / (end_depth - start_depth)

    npz_data = {
        "data": data,
        "frames": frames,
        "columns": columns,
        "length": length,
        "angle": angle,
        "zoom": zoom,
        "program": program,
        "start_depth": start_depth,
        "end_depth": end_depth,
        "base_point": base_point,
    }
    f_raw.close()
    return npz_data