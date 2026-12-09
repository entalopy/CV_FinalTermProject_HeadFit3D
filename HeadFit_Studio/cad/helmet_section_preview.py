"""Fast intersections of sampled design sections, before any solid is built."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from shapely import LineString, Polygon, box, polygonize, union_all


AXES = {'X': (1, 2), 'Y': (0, 2), 'Z': (0, 1)}


def guide_intersections(guide, axis, value):
    """Intersect the displayed input polyline with another CAD section plane."""
    if guide['axis'] == axis or not guide['points']:
        return np.empty((0, 3)), np.empty((0, 2, 3))
    coordinates = np.full((len(guide['points']), 3), float(guide['value']))
    coordinates[:, AXES[guide['axis']]] = guide['points']
    if guide['kind'] in ('inner', 'hole') and len(coordinates) > 2:
        coordinates = np.vstack([coordinates, coordinates[0]])
    dimension = 'XYZ'.index(axis)
    distances = coordinates[:, dimension] - value
    on_plane = np.abs(distances) <= 1e-7
    runs = on_plane[:-1] & on_plane[1:]
    segments = np.stack([coordinates[:-1][runs], coordinates[1:][runs]], axis=1)
    crossing = ((distances[:-1] * distances[1:]) < 0) & ~on_plane[:-1] & ~on_plane[1:]
    starts, ends = coordinates[:-1][crossing], coordinates[1:][crossing]
    distance = distances[:-1][crossing]
    fraction = distance / (distance - distances[1:][crossing])
    points = np.unique(np.round(np.vstack([coordinates[on_plane], starts + fraction[:, None] * (ends - starts)]), 7), axis=0)
    points[:, dimension] = value
    segments[:, :, dimension] = value
    return points, segments


def profile_facets(rows):
    """Represent the design rings as small patches for line intersection only."""
    rings = np.asarray(rows)
    next_point = np.roll(rings, -1, axis=1)
    sides_a = np.stack((rings[:-1], next_point[:-1], rings[1:]), axis=2)
    sides_b = np.stack((next_point[:-1], next_point[1:], rings[1:]), axis=2)
    caps = []
    for ring in (rings[0], rings[-1]):
        center = np.broadcast_to(ring.mean(axis=0), ring.shape)
        caps.append(np.stack((ring, np.roll(ring, -1, axis=0), center), axis=1))
    return np.concatenate([sides_a.reshape(-1, 3, 3), sides_b.reshape(-1, 3, 3), *caps])


def patch_section(patches, axis, value):
    direction = 'XYZ'.index(axis)
    right = np.roll(patches, -1, axis=1)
    # Avoid slicing coincident vertices on the symmetry plane. The offset must
    # survive the later endpoint rounding so short links do not disappear.
    distance = patches[:, :, direction] - (value + 2e-4)
    other = np.roll(distance, -1, axis=1)
    intersects = (distance < 0.) != (other < 0.)
    a = patches[intersects]
    b = right[intersects]
    weight = (distance[intersects] / (distance - other)[intersects])[:, None]
    local = (a + (b - a) * weight)[:, AXES[axis]].reshape(-1, 2, 2)
    return local[np.linalg.norm(local[:, 0] - local[:, 1], axis=1) > 1e-7]


def section_region(patches, axis, value):
    segments = np.round(patch_section(patches, axis, value),5)
    lines = [LineString(line) for line in segments if np.any(line[0]!=line[1])]
    if not lines:
        return Polygon()
    return union_all(polygonize(lines).geoms)


def _bounded_region(region, axis, value, floor, ceiling=None):
    if region.is_empty:
        return region
    lo, bottom, hi, top = region.bounds
    margin = 2.
    if axis == 'X':
        y = np.linspace(lo-margin, hi+margin, 251)
        lower = floor(y)
        upper = ceiling(y) if ceiling is not None else np.full_like(y, top+margin)
        outline = np.c_[np.r_[y, y[::-1]], np.r_[lower, upper[::-1]]]
        if np.any(upper < lower):
            return region.intersection(Polygon(outline).buffer(0))
        return region.intersection(Polygon(outline))
    if axis == 'Y':
        lower = float(floor(value))
        upper = float(ceiling(value)) if ceiling is not None else top+margin
        return region.intersection(box(lo-margin, lower, hi+margin, upper)) if lower < upper else Polygon()
    y = np.linspace(bottom-margin, top+margin, 360)
    allowed = (value >= floor(y)) & ((value <= ceiling(y)) if ceiling is not None else True)
    starts = np.flatnonzero(allowed & ~np.r_[False, allowed[:-1]])
    ends = np.flatnonzero(allowed & ~np.r_[allowed[1:], False])
    bands = [box(lo-margin, y[max(0, a-1)], hi+margin, y[min(len(y)-1, b+1)]) for a,b in zip(starts,ends)]
    return region.intersection(union_all(bands)) if bands else Polygon()


def _lines(region, axis, value):
    output = []
    sections = [region] if region.geom_type == 'Polygon' else getattr(region, 'geoms', ())
    u,v = AXES[axis]
    for polygon in sections:
        if polygon.geom_type != 'Polygon' or polygon.is_empty:
            continue
        for line in (polygon.exterior, *polygon.interiors):
            xy = np.asarray(line.coords)
            xyz = np.full((len(xy), 3), value, dtype=float)
            xyz[:, u], xyz[:, v] = xy.T
            output.append(xyz)
    return output


@dataclass
class SectionPreview:
    inner_patches: np.ndarray
    outer_patches: np.ndarray
    points: np.ndarray
    design: object
    rim: Callable
    highest_rim: float
    roof: Callable | None = None
    notes: tuple = ()
    frontal_rim: np.ndarray | None = None
    frontal_inner_roof: np.ndarray | None = None
    frontal_outer_roof: np.ndarray | None = None
    opening_z: float | None = None

    def curves(self, axis, value):
        inner = section_region(self.inner_patches, axis, value)
        outer = section_region(self.outer_patches, axis, value)
        side_floor = self.rim
        side_roof = self.roof if self.frontal_inner_roof is None else None
        # Use a finite value below both uncut sections when the frontal cutter supplies the floor.
        if self.frontal_rim is not None:
            bottom = min(self.inner_patches[:, :, 2].min(), self.outer_patches[:, :, 2].min()) - 2.
            side_floor = lambda y: np.full_like(y, bottom, dtype=float)
        shell_ceiling = None if side_roof is None else lambda y: side_roof(y) + 7.5
        inner = _bounded_region(inner, axis, value, side_floor, side_roof)
        outer = _bounded_region(outer, axis, value, side_floor, shell_ceiling)
        if self.frontal_rim is not None:
            cut = section_region(self.frontal_rim, axis, value)
            inner, outer = inner.difference(cut), outer.difference(cut)
        if self.frontal_inner_roof is not None:
            inner = inner.difference(section_region(self.frontal_inner_roof, axis, value))
            outer = outer.difference(section_region(self.frontal_outer_roof, axis, value))
        if self.opening_z is not None:
            if axis == 'Z':
                if value > self.opening_z:
                    return [], []
            else:
                x = self.outer_patches[:,:,AXES[axis][0]]
                low = self.outer_patches[:,:,2].min()-2.
                below = box(x.min()-2.,low,x.max()+2.,self.opening_z)
                inner, outer = inner.intersection(below), outer.intersection(below)
        return _lines(outer.difference(inner), axis, value), _lines(inner, axis, value)

    def inner_section(self, height):
        return self.curves('Z', height)[1]
