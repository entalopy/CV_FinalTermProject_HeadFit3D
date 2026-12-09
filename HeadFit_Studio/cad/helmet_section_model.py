"""CAD and measurement operations for the observed-head section editor."""

from dataclasses import dataclass, field
from pathlib import Path
import csv
import json
import os
import uuid

import cadquery as cq
import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.TopAbs import TopAbs_IN
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
from scipy.spatial import ConvexHull

from build_road_webcam import COUNT, RIM
from helmet_from_feature_sections import (
    check_solid, closest_distances, fill_sparse_sectors, loft, make_profiles,
    radial, rear_rim_cutter, rear_rim_height, spline_wire, triangulated_solid,
    vent_layout, volume,
)
from helmet_section_preview import AXES, SectionPreview, patch_section, profile_facets


PRESETS = {
    'boxing': ('권투 헤드기어', (47., 40., 18., 12., 20., 23.)),
    'motorcycle': ('오토바이용', (67., 50., 23., 10., 8., 8.)),
    'bicycle': ('자전거용', (26., 27., 36., 36., 24., 13.)),
}


@dataclass
class Cloud:
    points: np.ndarray
    filename: Path
    offset: tuple


@dataclass
class Design:
    clearance: float = 8.
    measured_circumference: float | None = None
    standard_holes: bool = True
    guides: list[dict] = field(default_factory=list)
    preset: str = 'custom'


@dataclass
class Helmet:
    body: cq.Shape
    cavity: cq.Shape
    points: np.ndarray
    design: Design
    interference: int
    tested: int
    notes: list[str]
    highest_rim: float
    hit_points: np.ndarray


class InterferenceError(ValueError):
    def __init__(self, model):
        self.points = model.hit_points
        super().__init__(f'관측점 {model.interference}개가 헬멧 재료와 0.3 mm 넘게 겹쳐요. 빨간 점 주변의 천장선이나 내곽을 조정해 주세요.')


class RoofRimGapError(ValueError):
    minimum = 12.
    plane_axis = 'X'
    plane_value = 0.

    def __init__(self, y, z, floor):
        super().__init__('천장선과 하단 림이 가까워요.')
        self.violations = sorted(zip(y,z,floor), key=lambda row: row[1]-row[2])
        self.points = np.c_[np.zeros(len(y)),y,z]


class RoofRangeError(ValueError):
    plane_axis = 'X'
    plane_value = 0.

    def __init__(self, controls, bounds):
        self.bounds = tuple(float(value) for value in bounds)
        indices = np.flatnonzero((controls[:, 0] < bounds[0]) | (controls[:, 0] > bounds[1]))
        self.outside_roof_points = [(int(index)+1, *controls[index]) for index in indices]
        y, z = controls[indices].T
        self.points = np.c_[np.zeros(len(y)), y, z]
        super().__init__('천장선의 점이 중앙 단면의 앞뒤 범위를 벗어났어요.')


def load_cloud(path, normalize=False):
    """Read the vertex properties of common ASCII or binary PLY point files."""
    path = Path(path)
    scalar = {'char':'i1','uchar':'u1','short':'i2','ushort':'u2','int':'i4','uint':'u4',
              'float':'f4','double':'f8','int8':'i1','uint8':'u1','int16':'i2','uint16':'u2',
              'int32':'i4','uint32':'u4','float32':'f4','float64':'f8'}
    with path.open('rb') as stream:
        if stream.readline().strip() != b'ply':
            raise ValueError('PLY 점군 파일을 선택하세요.')
        properties = []
        count = 0
        mode = ''
        element = ''
        elements = []
        for raw_line in stream:
            parts = raw_line.decode('ascii').split()
            if not parts:
                continue
            if parts[0] == 'end_header':
                break
            if parts[0] == 'format':
                mode = parts[1]
            if parts[0] == 'element':
                element = parts[1]
                elements.append(element)
                if element == 'vertex':
                    count = int(parts[2])
                if element == 'face' and int(parts[2]):
                    raise ValueError('면이 포함된 PLY예요. 원래 관측 특징점 점군을 선택하세요.')
            if parts[0] == 'property' and element == 'vertex':
                if len(parts) != 3 or parts[1] not in scalar:
                    raise ValueError('이 PLY의 점 속성 형식을 읽을 수 없어요.')
                properties.append((parts[2], scalar[parts[1]]))
        else:
            raise ValueError('PLY 헤더가 끝나지 않았어요.')
        names = [name for name, _ in properties]
        if count < 60 or elements[0:1] != ['vertex'] or not all(name in names for name in ('x','y','z')):
            raise ValueError('XYZ 좌표가 있는 두상 점군 60점 이상이 필요해요.')
        if mode == 'ascii':
            xyz = np.loadtxt(stream, max_rows=count, usecols=[names.index(axis) for axis in 'xyz'])
        elif mode in ('binary_little_endian','binary_big_endian'):
            endian = '<' if mode == 'binary_little_endian' else '>'
            rows = np.fromfile(stream, dtype=np.dtype([(name, endian + typ) for name, typ in properties]), count=count)
            xyz = np.column_stack([rows[axis] for axis in 'xyz']).astype(float)
        else:
            raise ValueError('지원하는 PLY 형식은 ASCII와 바이너리예요.')
    if len(xyz) != count or not np.isfinite(xyz).all():
        raise ValueError('읽은 점 개수 또는 좌표를 확인할 수 없어요.')
    scale = np.ptp(xyz, axis=0)
    if np.any(scale < 35) or np.any(scale > 650):
        raise ValueError('점군의 단위를 mm로 확인해 주세요. 좌우 X, 앞뒤 Y, 위 Z를 사용해요.')
    offset = np.zeros(3)
    if normalize:
        offset[:2] = (np.percentile(xyz[:, :2], 95, axis=0) + np.percentile(xyz[:, :2], 5, axis=0)) / 2
        offset[2] = np.percentile(xyz[:, 2], 90) - 96.
    return Cloud(xyz - offset, path, tuple(float(v) for v in offset))


def section(shape, axis, value, spacing=1.5):
    normal = np.zeros(3)
    normal['XYZ'.index(axis)] = 1.
    cut = BRepAlgoAPI_Section(shape.wrapped, gp_Pln(gp_Pnt(*(normal * value)), gp_Dir(*normal)), False)
    cut.Approximation(True)
    cut.Build()
    if not cut.IsDone():
        raise ValueError(f'{axis}={value:g} 단면을 계산할 수 없어요.')
    return [
        np.array([p.toTuple() for p in edge.sample(max(3, int(edge.Length() / spacing) + 1))[0]])
        for edge in cq.Shape.cast(cut.Shape()).Edges()
        if edge.Length() > 1e-5
    ]


def dimensions(model, height):
    near = model.points[np.abs(model.points[:, 2] - height) <= 8., :2]
    metrics = {'z_mm':float(height), 'head_points':len(near), 'coverage':0,
               'observed_widths_mm':None, 'head_estimate_mm':None, 'inner_widths_mm':None,
               'inner_perimeter_mm':None, 'entered_circumference_mm':model.design.measured_circumference}
    if len(near) >= 8:
        center = np.array([0., (np.percentile(near[:, 1], 4) + np.percentile(near[:, 1], 96)) / 2])
        augmented, coverage = fill_sparse_sectors(near, center)
        metrics['coverage'] = int(sum(count >= 4 for count in coverage))
        metrics['observed_widths_mm'] = np.ptp(near, axis=0).tolist()
        if np.linalg.matrix_rank(augmented - augmented.mean(axis=0)) == 2:
            hull = ConvexHull(augmented)
            metrics['head_estimate_mm'] = float(hull.area)
    inner = []
    if height > model.highest_rim + .01:
        inner = model.inner_section(height) if isinstance(model, SectionPreview) else section(model.cavity, 'Z', height)
    metrics['partial_at_rim'] = height <= model.highest_rim + .01
    if inner:
        metrics['inner_widths_mm'] = np.ptp(np.vstack(inner)[:, :2], axis=0).tolist()
        metrics['inner_perimeter_mm'] = float(sum(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() for line in inner))
    return metrics


def profile_guide(points, baseline, height_bounds=None):
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < 2 or not np.isfinite(array).all():
        raise ValueError('Y와 Z 좌표가 있는 점을 2개 이상 찍어 주세요.')
    order = np.argsort(array[:, 0])
    horizontal, height = array[order].T
    spacing = np.diff(horizontal)
    if height_bounds is None:
        if np.any(spacing == 0.):
            raise ValueError('하단 림은 같은 Y에서 높이를 하나만 지정할 수 있어요.')
    else:
        low, high = height_bounds
        if np.any(spacing < 2.):
            raise ValueError('서로 2 mm 이상 떨어진 가로 위치에 점 2개 이상을 찍어 주세요.')
        if np.any((height < low) | (height > high)):
            raise ValueError(f'선의 높이는 {low:g}~{high:g} mm 범위에서 지정해 주세요.')
    ends = np.array([horizontal[0] - 22., horizontal[-1] + 22.])
    h = np.r_[ends[0], horizontal, ends[1]]
    bottom, top = baseline(ends)
    z = np.r_[bottom, height, top]

    def line(xy):
        x = np.asarray(xy)
        return np.where((h[0] <= x) & (x <= h[-1]), np.interp(x, h, z), baseline(x))

    return line


def _loft_warped(rows, label):
    wires = []
    for row in rows:
        if np.ptp(row[:, 2]) < 1e-6:
            wires.append(spline_wire(row))
            continue
        edges = [
            cq.Edge.makeSpline([cq.Vector(*row[i % COUNT]) for i in range(j * COUNT // 4, (j + 1) * COUNT // 4 + 1)])
            for j in range(4)
        ]
        wires.append(cq.Wire.assembleEdges(edges))
    shape = cq.Solid.makeLoft(wires, ruled=True)
    check_solid(shape, label)
    return shape


def roof_envelope(upper):
    horizontal, height = upper[np.argsort(upper[:, 0])].T
    grid = np.linspace(horizontal.min(), horizontal.max(), 200)
    peak = []
    for y in grid:
        distance = np.abs(horizontal - y)
        near = distance <= .85
        peak.append(height[near].max() if near.any() else height[distance.argmin()])
    return grid, np.asarray(peak)


def edit_roof(inside, outside, guide, shoulder, floor, *, exact):
    segments = patch_section(profile_facets(inside), 'X', 0.)
    cut = segments.reshape(-1, 2)
    cutoff = shoulder + 4.
    a, b = segments[:, 0], segments[:, 1]
    crosses = (a[:, 1] < cutoff) != (b[:, 1] < cutoff)
    start, end = a[crosses], b[crosses]
    weight = (cutoff - start[:, 1]) / (end[:, 1] - start[:, 1])
    shoulder_intersections = start + weight[:, None] * (end - start)
    upper = np.vstack((cut[cut[:, 1] >= cutoff], shoulder_intersections))
    if not len(upper):
        raise ValueError('중앙 천장 단면을 찾을 수 없어요. 점군의 좌표 기준과 착용 내곽을 확인하세요.')
    grid, peak = roof_envelope(upper)
    controls = np.asarray(guide, float)
    lowered = (controls[:, 1].min() < shoulder + 12.
               or np.min(controls[:, 1] - np.interp(controls[:, 0], grid, peak)) < -24.)
    # A lower ceiling cuts the cavity sidewall as well as the original roof.
    domain = cut[:, 0] if lowered else upper[:, 0]
    bounds = (domain.min() - .7, domain.max() + .7)
    if np.any((controls[:, 0] < bounds[0]) | (controls[:, 0] > bounds[1])):
        raise RoofRangeError(controls, bounds)
    if lowered:
        roof = lowered_roof(controls, floor, inside[-1][0, 2])
        return inside, outside, roof
    if exact:
        base = loft(inside, 'base cavity')
        solid_cut = np.vstack(section(base, 'X', 0., spacing=.7))[:, 1:]
        exact_upper = solid_cut[solid_cut[:, 1] > cutoff]
        if len(exact_upper):
            grid, peak = roof_envelope(exact_upper)
    baseline = lambda y: np.interp(y, grid, peak)
    line = profile_guide(controls, baseline, (shoulder + 12., max(peak) + 24.))
    apex = float(inside[-1][:, 1].mean())
    def warp(rows):
        revised = []
        for index, row in enumerate(rows):
            row = row.copy()
            y = row[:, 1]
            weight = np.clip((row[:, 2] - shoulder) / np.maximum(baseline(y) - shoulder, 12.), 0., 1.)
            delta = line(y) - baseline(y)
            if index == len(rows) - 1:
                # Solid loft end caps must remain planar.
                row[:, 2] += float(line(apex) - baseline(apex))
            else:
                row[:, 2] += weight**2 * delta
            revised.append(row)
        return revised
    return warp(inside), warp(outside), None


def lowered_roof(controls, floor, base_top):
    """A low roof is a ceiling cut through the original design envelopes."""
    order = np.argsort(controls[:, 0])
    y, z = controls[order].T
    if len(y) < 2 or np.any(np.diff(y) < 2.):
        raise ValueError('천장선은 가로 좌표가 2 mm 이상 떨어진 점 2개 이상이 필요해요.')
    rim_z = floor(y)
    narrow = z < rim_z + RoofRimGapError.minimum
    if np.any(narrow):
        raise RoofRimGapError(y[narrow],z[narrow],rim_z[narrow])
    h = np.r_[y[0] - 24., y]
    elevations = np.r_[base_top + 20., z]
    slope = np.clip((z[-1]-z[-2])/(y[-1]-y[-2]), -1.5, 0.)
    def roof(value):
        value = np.asarray(value)
        tail = np.maximum(z[-1] + (value-y[-1])*slope, floor(value)+RoofRimGapError.minimum)
        return np.where(value > y[-1], tail, np.interp(value, h, elevations))
    return roof


def linear_edge_points(x, y, z):
    """Drop intermediate samples on a straight edge before creating a CAD wire."""
    slopes = np.diff(z) / np.diff(y)
    keep = np.r_[True, np.abs(np.diff(slopes)) > 1e-8, True]
    return [cq.Vector(x, a, b) for a, b in zip(y[keep], z[keep])]


def clip_roof(shape, roof, margin, control_y):
    bounds = shape.BoundingBox()
    lows = np.min(control_y) - 24.
    y = np.unique(np.r_[np.linspace(bounds.ymin-8.,bounds.ymax+8.,78),control_y,lows])
    x = bounds.xmin - 8.
    cutline = linear_edge_points(x, y, roof(y)+margin)
    zmax = max(bounds.zmax, max(v.z for v in cutline)) + 8.
    a = cq.Vector(x,y[0],zmax)
    b = cq.Vector(x,y[-1],zmax)
    wire = cq.Wire.makePolygon([*cutline,b,a], close=True)
    cutter = cq.Solid.extrudeLinear(wire, [], (bounds.xlen+16.,0.,0.))
    result = shape.cut(cutter)
    check_solid(result,'낮춘 천장')
    return result


def ring_at(rows, levels, height):
    index = int(np.searchsorted(levels, height))
    if index == 0:
        return rows[0].copy()
    if index == len(levels):
        return rows[-1].copy()
    ratio = (height-levels[index-1])/(levels[index]-levels[index-1])
    return rows[index-1]*(1-ratio) + rows[index]*ratio


def inner_displacement(reference, guide):
    values = np.asarray(guide['points'], dtype=float)
    center = np.array([0., reference[:, 1].mean()])
    vectors = values - center
    angle = np.arctan2(vectors[:, 1], vectors[:, 0]) % (2*np.pi)
    order = np.argsort(angle)
    angle = angle[order]
    radius = np.linalg.norm(vectors, axis=1)[order]
    gaps = np.diff(np.r_[angle, angle[0]+2*np.pi])
    if len(radius) < 4 or gaps.max() > np.pi*.85 or gaps.min() < .08:
        raise ValueError('내곽 둘레를 한 바퀴 돌며 가급적 균등하게 4점 이상 찍어 주세요.')
    old_radius = np.linalg.norm(reference[:, :2] - center, axis=1)
    bearing = np.arctan2(reference[:, 1]-center[1], reference[:, 0]) % (2*np.pi)
    delta = np.interp(bearing, angle, radius, period=2*np.pi) - old_radius
    if np.any(abs(delta) > 26.):
        raise ValueError('내곽은 한 번에 기존 윤곽에서 26 mm 이내로 움직여 주세요.')
    return delta[:, None] * np.c_[np.cos(bearing), np.sin(bearing)]


def connect_edited_rings(rows, edits):
    """Replace affected bands with straight lofts between their chosen rings."""
    levels = np.array([row[0,2] for row in rows])
    groups = []
    for height, shift in edits:
        if not groups or height-groups[-1][-1][0] > 46.:
            groups.append([])
        groups[-1].append((height,shift))
    result = []
    intervals = []
    for group in groups:
        low = max(levels[0], group[0][0]-23.)
        high = min(levels[-1], group[-1][0]+23.)
        intervals.append((low,high))
        if low < group[0][0]:
            result.append((low, ring_at(rows, levels, low)))
        for height, shift in group:
            ring = ring_at(rows, levels, height)
            ring[:, :2] += shift
            result.append((height, ring))
        if high > group[-1][0]:
            result.append((high, ring_at(rows, levels, high)))
    for height, row in zip(levels, rows):
        if all(not low <= height <= high for low,high in intervals):
            result.append((height,row))
    return [row for _, row in sorted(result,key=lambda item:item[0])]


def angular_edit(inside, outside, guides):
    levels = np.array([row[0,2] for row in inside])
    edits = {}
    for guide in guides:
        height = float(guide['value'])
        if not levels[1] <= height <= levels[-1] - 13.:
            raise ValueError('내곽은 하단에서 천장보다 13 mm 낮은 Z 사이에서 수정하세요.')
        edits[height] = inner_displacement(ring_at(inside,levels,height),guide)
    ordered = sorted(edits.items())
    return connect_edited_rings(inside,ordered), connect_edited_rings(outside,ordered)


def rim_cutter(bounds, guide, height, *, preset_knots=(), original=False):
    if guide is None and original:
        return rear_rim_cutter(bounds)
    x, lo, hi = bounds.xmin-8., bounds.ymin-12., bounds.ymax+12.
    control_y = np.asarray(guide)[:, 0] if guide is not None else np.empty(0)
    if len(control_y):
        control_y = np.r_[control_y,control_y.min()-22.,control_y.max()+22.]
    control_y = np.r_[control_y,preset_knots]
    in_span = control_y[(control_y >= lo) & (control_y <= hi)]
    y = np.unique(np.r_[np.linspace(lo, hi, 45), in_span])
    z = height(y)
    # Keep the closing edge under both the rim and the existing outer shape.
    bottom = min(bounds.zmin, float(z.min())) - 10.
    rim = linear_edge_points(x, y, z)
    low_end = cq.Vector(x, hi, bottom)
    low_start = cq.Vector(x, lo, bottom)
    return cq.Solid.extrudeLinear(cq.Wire.makePolygon([*rim,low_end,low_start], close=True),
                                  [], (bounds.xlen+16., 0., 0.))


def frontal_surface(profiles, guides, baseline):
    """Sample one height surface from the X–Z guides and their Y locations."""
    if not guides:
        return None
    lo, hi = np.min(profiles, axis=(0, 1)), np.max(profiles, axis=(0, 1))
    planes = np.array(sorted(guides))
    if planes[0] <= lo[1] or planes[-1] >= hi[1]:
        raise ValueError('정면 편집 위치 Y를 헬멧 재료가 보이는 단면으로 옮겨 주세요.')
    knots_x = np.concatenate([np.asarray(guides[plane])[:, 0] for plane in planes])
    left, right = lo[0] - 10., hi[0] + 10.
    x = np.unique(np.r_[np.linspace(left, right, 33), knots_x[(left < knots_x) & (knots_x < right)]])
    before, after = planes[0] - 36., planes[-1] + 36.
    endpoints = np.r_[before, planes, after]
    changes = [np.zeros_like(x)]
    for plane in planes:
        controls = np.asarray(guides[plane], dtype=float)
        if len(np.unique(controls[:, 0])) != len(controls):
            raise ValueError('정면 편집에서는 같은 X 위치에 높이 Z 하나를 찍어 주세요.')
        original = float(baseline(plane))
        flat = lambda values: np.full_like(values, original, dtype=float)
        target = profile_guide(controls, flat)
        changes.append(target(x) - original)
    changes.append(np.zeros_like(x))
    span = np.linspace(lo[1] - 10., hi[1] + 10., 25)
    extra_y = endpoints[(span[0] < endpoints) & (endpoints < span[-1])]
    # Remove nearly identical planes before building a ruled solid.
    span = span[np.min(np.abs(span[:, None] - extra_y), axis=1) > .04]
    yy = np.sort(np.r_[span, extra_y])
    displacement = np.stack([np.interp(yy,endpoints,z,left=0.,right=0.) for z in np.asarray(changes).T], axis=1)
    height = baseline(yy)[:, None] + displacement
    return np.stack((np.broadcast_to(x, height.shape),
                     np.broadcast_to(yy[:, None], height.shape), height), axis=-1)


def cutter_sections(surface, profiles, *, above=False, allowance=0.):
    surface = surface.copy()
    surface[:, :, 2] += allowance
    slopes = np.diff(surface[:,:,2],axis=1) / np.diff(surface[:,:,0],axis=1)
    keep = np.r_[True, np.any(abs(np.diff(slopes,axis=1)) > 1e-8,axis=0), True]
    surface = surface[:,keep,:]
    z = np.r_[surface[:, :, 2].ravel(), profiles[:, :, 2].ravel()]
    closure = (z.max() + 10.) if above else (z.min() - 10.)
    ends = surface[:, [-1, 0], :].copy()
    ends[:, :, 2] = closure
    return np.concatenate((surface, ends), axis=1)


def frontal_cuts(outside, design, floor, ceiling):
    """Share the sampled cutting sections between the preview and the CAD build."""
    profiles = np.asarray(outside)
    rim = {float(g['value']): g['points'] for g in design.guides if g['axis'] == 'Y' and g['kind'] == 'rim'}
    roof = {float(g['value']): g['points'] for g in design.guides if g['axis'] == 'Y' and g['kind'] == 'roof'}
    rim_surface = frontal_surface(profiles, rim, floor)
    closing_roof = profiles[:, :, 2].max() + 15.
    if ceiling is None:
        ceiling = lambda y: np.full_like(y, closing_roof, dtype=float)
    roof_surface = frontal_surface(profiles, roof, ceiling)
    return (
        None if rim_surface is None else cutter_sections(rim_surface, profiles),
        None if roof_surface is None else cutter_sections(roof_surface, profiles, above=True),
        None if roof_surface is None else cutter_sections(roof_surface, profiles, above=True, allowance=7.5),
    )


def loft_frontal_cutter(rows, label):
    wires = [cq.Wire.makePolygon([cq.Vector(*p) for p in row],close=True) for row in rows]
    cutter = cq.Solid.makeLoft(wires, ruled=True)
    check_solid(cutter, label)
    return cutter


def hole_cut(body, guide):
    points = np.asarray(guide['points'], float)
    if len(points) < 3 or np.min(np.linalg.norm(points-np.roll(points, 1, axis=0), axis=1)) < .5:
        raise ValueError('구멍은 순서대로 3점 이상 찍어 닫힌 윤곽을 만드세요.')
    bounds = body.BoundingBox()
    if guide['axis'] == 'Z':
        base = max(float(guide['value']), bounds.zmin+2.)
        xyz = np.c_[points, np.full(len(points), base)]
        vector = (0.,0.,bounds.zmax-base+12.)
    else:
        xyz = np.c_[np.full(len(points), bounds.xmin-8.), points]
        vector = (bounds.xlen+16.,0.,0.)
    cut = cq.Solid.extrudeLinear(cq.Wire.makePolygon([cq.Vector(*p) for p in xyz], close=True), [], vector)
    check_solid(cut, '구멍 윤곽')
    revised = body.cut(cut)
    check_solid(revised, '편집 헬멧')
    if volume(body) - volume(revised) < 1.:
        raise ValueError('그린 구멍이 헬멧 재료와 겹치지 않아요.')
    if triangulated_solid(revised).euler_number >= triangulated_solid(body).euler_number:
        raise ValueError('닫힌 벽을 관통하는 구멍을 만들지 못했어요. 윤곽과 단면 높이를 조정해 주세요.')
    return revised


def preset_floor(inside, preset):
    if preset == 'custom':
        return rear_rim_height, np.empty(0)
    reference = min(inside,key=lambda row:abs(row[0,2]-RIM))
    lo, hi = reference[:,1].min(), reference[:,1].max()
    knots = lo + np.asarray([0.,.15,.30,.52,.76,1.])*(hi-lo)
    heights = PRESETS[preset][1]
    return lambda y: np.interp(y,knots,heights), knots


def crown_opening(design):
    return 94. if design.preset == 'boxing' else None


def cut_vent_and_strap_openings(body, design, bounds, floor):
    if design.preset in ('custom','bicycle'):
        for name, profile in vent_layout().items():
            cut = cq.Solid.extrudeLinear(spline_wire(profile), [], (0, 0, bounds.zmax-profile[0,2]+10))
            body = body.cut(cut)
            check_solid(body, name)

    if design.preset == 'boxing':
        ear_y = bounds.ymin + .55*bounds.ylen
        cuts = [(ear_y,float(floor(ear_y))+32.,28.,16.), (-58.,43.,18.,4.), (62.,37.,18.,4.)]
    elif design.preset == 'motorcycle':
        cuts = [(-36.,34.,20.,4.), (58.,27.,20.,4.)]
    else:
        cuts = [(y,RIM+15.,22.,4.) for y in (-62.,61.)]
    for y,z,length,width in cuts:
        plane = cq.Plane(origin=(bounds.xmin-10.,y,z), xDir=(0,1,0), normal=(1,0,0))
        body = body.cut(cq.Workplane(plane).slot2D(length,width).extrude(bounds.xlen+20.).val())
        check_solid(body, '귀 개구와 스트랩홀' if design.preset == 'boxing' else '스트랩홀')
    return body


def design_profiles(cloud, design, *, exact=False):
    if not 3. <= design.clearance <= 25.:
        raise ValueError('내곽 여유는 3~25 mm 사이로 입력하세요.')
    if design.preset != 'custom' and design.preset not in PRESETS:
        raise ValueError('저장한 헬멧 종류를 읽을 수 없어요.')
    wall = {'boxing':10.,'motorcycle':11.}.get(design.preset,7.5)
    try:
        inside, outside, points, _, cap = make_profiles(
            cloud.points, design.clearance, rear_coverage=True, side_wall=wall,
        )
    except (ValueError, IndexError, AssertionError) as exc:
        raise ValueError('이 점군에서 기본 단면을 만들 수 없어요. 단위, 좌표 방향, 낮은 위치의 후두부 관측을 확인하세요.') from exc
    roof = None
    rim = None
    inner_guides = []
    baseline_floor, floor_knots = preset_floor(inside, design.preset)
    for guide in design.guides:
        if guide['kind'] == 'inner':
            inner_guides.append(guide)
        elif guide['kind'] == 'roof' and guide['axis'] == 'X':
            roof = guide['points']
        elif guide['kind'] == 'rim' and guide['axis'] == 'X':
            rim = guide['points']
    if inner_guides:
        inside, outside = angular_edit(inside, outside, inner_guides)
    floor = baseline_floor if rim is None else profile_guide(rim, baseline_floor)
    limit = None
    if roof is not None:
        inside, outside, limit = edit_roof(inside,outside,roof,cap['last_supported_section_mm'],floor,exact=exact)
    return inside, outside, points, roof, rim, floor, limit, floor_knots


def preview_helmet(cloud, design):
    inside, outside, points, roof, rim, floor, limit, _ = design_profiles(cloud,design)
    notes = []
    if design.preset != 'custom':
        notes.append(PRESETS[design.preset][0])
    if any(guide['kind']=='inner' for guide in design.guides):
        notes.append('편집 내곽 사이 직선 연결')
    front_rim, front_inner, front_outer = frontal_cuts(outside, design, floor, limit)
    if limit is not None:
        guide = np.asarray(roof)
        near = points[(abs(points[:,0])<=8.) & (points[:,1]>=guide[:,0].min()) & (points[:,1]<=guide[:,0].max())]
        n = int((near[:,2] >= limit(near[:,1])).sum())
        if n:
            notes.append(f'중앙 관측점 {n}개가 천장선 위쪽에 있어요')
        notes.append('낮춘 천장 · 형상 생성에서 관통과 간섭 검사')
    if any(guide['kind']=='hole' for guide in design.guides):
        notes.append('보라색 구멍선은 형상 생성 시 절삭')
    if front_rim is not None or front_inner is not None:
        notes.append('정면 편집선은 인접 Y 단면으로 직선 연결')
    rim_max = float(np.max(floor(np.linspace(-170.,170.,500)))) if front_rim is None else float(front_rim[:, :-2, 2].max())
    return SectionPreview(
        profile_facets(inside), profile_facets(outside), points, design, floor, rim_max, limit, tuple(notes),
        frontal_rim=None if front_rim is None else profile_facets(front_rim),
        frontal_inner_roof=None if front_inner is None else profile_facets(front_inner),
        frontal_outer_roof=None if front_outer is None else profile_facets(front_outer),
        opening_z=crown_opening(design),
    )


def build_helmet(cloud, design):
    inside, outside, points, roof, rim, rim_height, limit, floor_knots = design_profiles(cloud,design,exact=True)
    front_rim, front_inner, front_outer = frontal_cuts(outside, design, rim_height, limit)
    warped = roof is not None and limit is None
    cavity = _loft_warped(inside,'착용공간') if warped else loft(inside,'착용공간')
    outer = _loft_warped(outside,'외피') if warped else loft(outside,'외피')
    if front_inner is not None:
        cavity = cavity.cut(loft_frontal_cutter(front_inner, '정면 안쪽 천장 절삭'))
        outer = outer.cut(loft_frontal_cutter(front_outer, '정면 바깥 천장 절삭'))
        check_solid(cavity, '정면 착용공간')
        check_solid(outer, '정면 외피')
    elif limit is not None:
        control_y = np.asarray(roof)[:,0]
        cavity = clip_roof(cavity,limit,0.,control_y)
        outer = clip_roof(outer,limit,7.5,control_y)
    bounds = outer.BoundingBox()
    cutter = (rim_cutter(bounds,rim,rim_height,preset_knots=floor_knots,original=design.preset=='custom')
              if front_rim is None else loft_frontal_cutter(front_rim,'정면 하단 림 절삭'))
    body = outer.cut(cavity).cut(cutter)
    visible_cavity = cavity.cut(cutter)
    top = crown_opening(design)
    if top is not None:
        opening = cq.Solid.makeBox(bounds.xlen+20.,bounds.ylen+20.,max(20.,bounds.zmax-top+20.),
                                   cq.Vector(bounds.xmin-10.,bounds.ymin-10.,top))
        body = body.cut(opening)
        visible_cavity = visible_cavity.cut(opening)
    check_solid(body, '헬멧 하단')
    if design.standard_holes:
        body = cut_vent_and_strap_openings(body,design,bounds,rim_height)
    for guide in design.guides:
        if guide['kind'] == 'hole':
            body = hole_cut(body, guide)
    approved = points[points[:, 2] >= rim_height(points[:, 1])] if front_rim is None else points
    if top is not None:
        approved = approved[approved[:,2] <= top]
    if not len(approved):
        raise ValueError('림 위에 비교할 관측점이 없어요.')
    candidates=approved[closest_distances(triangulated_solid(body),approved)<-.3]
    if len(candidates):
        # A tessellated vent or rim can give a negative surface distance outside the exact solid.
        classifier=BRepClass3d_SolidClassifier(body.Solids()[0].wrapped)
        confirmed=[]
        for point in candidates:
            classifier.Perform(gp_Pnt(*map(float,point)),.01)
            confirmed.append(classifier.State()==TopAbs_IN)
        hit_points=candidates[confirmed]
    else:
        hit_points=candidates
    overlap = len(hit_points)
    warnings = []
    if overlap:
        warnings.append(f'관측점 {overlap}개가 헬멧 재료와 0.3 mm 넘게 겹쳐요.')
    if len(points) < len(cloud.points):
        warnings.append(f'헬멧 단면 산정에서 고립 상부점 {len(cloud.points)-len(points)}개 제외')
    high_rim = (float(np.max(rim_height(np.linspace(bounds.ymin, bounds.ymax, 500))))
                if front_rim is None else float(front_rim[:, :-2, 2].max()))
    return Helmet(body, visible_cavity, points, design, overlap, len(approved), warnings, high_rim, hit_points)


def export_step(model, cloud, destination, planes, measurement_z):
    """Export a verified STEP, section CSV and the editing settings."""
    if model.interference:
        raise InterferenceError(model)
    file = Path(destination)
    csv_path = file.with_name(file.stem + '_단면좌표.csv')
    json_path = file.with_name(file.stem + '_편집값.json')
    temporary = file.with_name('.' + uuid.uuid4().hex + '.step')
    try:
        cq.exporters.export(model.body, str(temporary))
        restored = cq.importers.importStep(str(temporary)).val()
        check_solid(restored, 'STEP 검증')
        if abs(volume(restored) - volume(model.body)) > max(1., volume(model.body)*1e-5):
            raise ValueError('STEP을 다시 읽었을 때 체적이 달라졌어요.')
        with csv_path.open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.writer(stream)
            writer.writerow(['plane','plane_value_mm','geometry','curve','index','x_mm','y_mm','z_mm'])
            for axis, value in planes.items():
                for name, shape in [('helmet', restored), ('cavity', model.cavity)]:
                    for i, line in enumerate(section(shape, axis, value)):
                        for j, point in enumerate(line):
                            writer.writerow([axis, value, name, i, j, *(f'{v:.4f}' for v in point)])
        data = {'source_ply':str(cloud.filename), 'offset_subtracted_xyz_mm':cloud.offset,
                'planes_mm':planes, 'circumference_section':dimensions(model, measurement_z),
                'design':vars(model.design), 'interference_points':model.interference, 'tested_points':model.tested,
                'crown_note':'The head surface is unfilled. Crown curves and mirrored sectors are CAD design.'}
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temporary, file)
    finally:
        temporary.unlink(missing_ok=True)
    return file
