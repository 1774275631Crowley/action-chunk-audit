"""Place a sampled physical wire length on the mat without shortening it."""
import numpy as np
from scipy.interpolate import CubicSpline


def length_preserving_nodes(points, target_length, count, diameter, board, offset, yaw, margin):
    center = np.asarray(board['center_xy_m'])
    extent = np.asarray(board['size_xy_m']) / 2 - margin - diameter / 2
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    # Aspect changes keep a family's shape while making room for longer wires.
    ratios = sorted(np.geomspace(.32, 3.125, 61), key=lambda x: abs(np.log(x)))
    for ratio in ratios:
        shape = np.asarray(points) * [ratio, 1 / ratio]
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(shape, axis=0), axis=1))]
        dense = CubicSpline(distance, shape, axis=0)(np.linspace(0, distance[-1], 2400))
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
        grid = np.linspace(0, arc[-1], count + 1)
        xy = np.stack([np.interp(grid, arc, dense[:,i]) for i in range(2)], axis=1) @ rotation.T
        xy -= (xy.max(0) + xy.min(0)) / 2
        xy *= target_length / np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        for _ in range(5):
            z = np.full(count + 1, board['thickness_m'] + diameter / 2 + .0003)
            for j in range(count + 1):
                for i in range(j - 6):
                    if np.linalg.norm(xy[j] - xy[i]) < diameter * 1.2:
                        for k in range(max(0, j-3), min(count+1, j+4)):
                            z[k] = max(z[k], board['thickness_m'] + diameter/2 + .0003 + diameter*np.cos((k-j)*np.pi/8))
            xy_length = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            dz = np.diff(z)
            low, high = 0., 2.
            for _ in range(45):
                scale = (low + high)/2
                if np.sqrt((xy_length*scale)**2 + dz**2).sum() < target_length:low = scale
                else:high = scale
            xy *= (low + high)/2
        bounds = np.abs(xy).max(0)
        if np.any(bounds > extent):continue
        actual_offset = np.clip(offset, -extent+bounds, extent-bounds)
        nodes = np.column_stack([xy + center + actual_offset, z])
        lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
        if abs(lengths.sum() - target_length) > 1e-6:
            raise ValueError('Sampled physical length was not preserved')
        return nodes, {'requested_length_m': float(target_length),
                       'actual_centerline_length_m': float(lengths.sum()),
                       'shape_aspect_ratio_adjustment': float(ratio),
                       'requested_offset_xy_m': np.asarray(offset).tolist(),
                       'actual_offset_xy_m': actual_offset.tolist(),
                       'length_shortened_to_fit': False}
    raise ValueError('Wire length and shape do not fit the mat; refusing to silently shorten it')
