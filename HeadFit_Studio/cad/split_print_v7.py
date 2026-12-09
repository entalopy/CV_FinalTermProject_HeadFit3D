"""Split the fitted v6 helmet into two keyed FDM prototypes. Units: mm.

Keep the original CAD boundary. Approximate ONLY the buried joint section
with polygons, inward-offset it, then verify it stays inside the source.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import hashlib
import json

import cadquery as cq
import numpy as np
import trimesh
from shapely.geometry import Polygon


@dataclass
class SplitParameters:
    split_y_mm: float = 10.0
    wall_inset_mm: float = 2.0
    tongue_length_mm: float = 4.0
    side_clearance_mm: float = 0.25
    end_clearance_mm: float = 0.30
    root_overlap_mm: float = 0.40
    sample_pitch_mm: float = 0.30
    plate_mm: float = 256.0
    brim_mm: float = 5.0


def polygon_wire(polygon, y):
    return cq.Wire.makePolygon(
        [cq.Vector(x, y, z) for x, z in list(polygon.exterior.coords)[:-1]],
        close=True,
    )


def prism(polygon, start_y, length):
    return cq.Solid.extrudeLinear(polygon_wire(polygon, start_y), [], (0, length, 0))


def volume(shape):
    return sum(s.Volume() for s in shape.Solids())


def check_solid(shape, name):
    assert shape.isValid(), f'{name}: invalid BREP'
    assert len(shape.Solids()) == 1, f'{name}: not one connected solid'
    assert volume(shape) > 1, f'{name}: empty solid'


def export_mesh(shape, path):
    vertices, faces = shape.tessellate(0.06, 0.12)
    mesh = trimesh.Trimesh(
        vertices=np.asarray([v.toTuple() for v in vertices]),
        faces=np.asarray(faces), process=True,
    )
    mesh.export(path)
    loaded = trimesh.load_mesh(path, process=True)
    assert loaded.is_watertight and loaded.is_winding_consistent, path.name
    assert loaded.is_volume and len(loaded.split()) == 1, path.name
    return {
        'watertight': bool(loaded.is_watertight),
        'consistent_winding': bool(loaded.is_winding_consistent),
        'connected_components': len(loaded.split()),
        'triangles': len(loaded.faces),
        'bounds_mm': loaded.bounds.tolist(),
        'size_mm': loaded.extents.tolist(),
    }


def build(source: Path, output: Path, p: SplitParameters):
    assert p.wall_inset_mm > p.side_clearance_mm > 0
    assert p.tongue_length_mm > 0 and p.end_clearance_mm > 0
    output.mkdir(parents=True, exist_ok=True)
    original = cq.importers.importStep(str(source)).val()
    check_solid(original, 'source')
    b = original.BoundingBox()
    y = p.split_y_mm
    assert b.ymin < y < b.ymax
    front_box = cq.Solid.makeBox(b.xlen + 20, y-b.ymin+10, b.zlen+20,
                                 cq.Vector(b.xmin-10, b.ymin-10, b.zmin-10))
    rear_box = cq.Solid.makeBox(b.xlen + 20, b.ymax-y+10, b.zlen+20,
                                cq.Vector(b.xmin-10, y, b.zmin-10))
    front = original.intersect(front_box)
    rear = original.intersect(rear_box)
    section = cq.Workplane(cq.Plane(origin=(0,y,0), xDir=(1,0,0), normal=(0,1,0))).add(original).section().val()
    joint_records = []
    cutters = []
    tongues = []
    for face in section.Faces():
        assert not face.innerWires(), 'Section holes require explicit handling'
        points, _ = face.outerWire().sample(int(np.ceil(face.outerWire().Length()/p.sample_pitch_mm)))
        polygon = Polygon([(v.x, v.z) for v in points]).buffer(0)
        inset = polygon.buffer(-p.wall_inset_mm, quad_segs=4).simplify(0.05, preserve_topology=True)
        polygons = [inset] if inset.geom_type == 'Polygon' else list(inset.geoms)
        for poly in polygons:
            if poly.area < 5:
                continue
            assert not poly.interiors
            # Do not simplify this buffer: retain the specified transverse gap.
            groove = poly.buffer(p.side_clearance_mm, quad_segs=8)
            tongue = prism(poly, y-p.root_overlap_mm, p.tongue_length_mm+p.root_overlap_mm)
            cutter = prism(groove, y-0.10, p.tongue_length_mm+p.end_clearance_mm+0.10)
            outside_tongue = volume(tongue.cut(original, tol=1e-5))
            outside_groove = volume(cutter.cut(original, tol=1e-5))
            assert outside_tongue < 0.01 and outside_groove < 0.01, 'Joint breaches original surface'
            front = front.fuse(tongue, tol=1e-5)
            rear = rear.cut(cutter, tol=1e-5)
            tongues.append(tongue)
            cutters.append(cutter)
            joint_records.append({'tongue_area_mm2': poly.area,
                                  'groove_area_mm2': groove.area,
                                  'outside_source_mm3': outside_groove})
    assert joint_records, 'No usable joint sections'
    check_solid(front, 'front')
    check_solid(rear, 'rear')
    interference = volume(front.intersect(rear, tol=1e-5))
    outside = volume(front.cut(original, tol=1e-5))+volume(rear.cut(original, tol=1e-5))
    assert interference < 0.01 and outside < 0.01
    # Translating the front away along -Y must disengage without catching.
    insertion_checks = {}
    for offset in [0.5, 2.0, 4.5]:
        v = volume(front.translate((0,-offset,0)).intersect(rear, tol=1e-5))
        insertion_checks[str(offset)] = v
        assert v < 0.01, f'Joint catches at {offset} mm'
    report = {'source': str(source.resolve()), 'parameters': asdict(p),
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'joint_segments': joint_records, 'assembly_interference_mm3': interference,
              'material_outside_source_mm3': outside,
              'assembly_removed_clearance_volume_mm3': volume(original)-volume(front)-volume(rear),
              'disengagement_interference_mm3': insertion_checks, 'parts': {}}
    for name, shape in [('Helmet_Front_Male', front), ('Helmet_Rear_Female', rear)]:
        step = output/f'{name}.step'
        cq.exporters.export(shape, str(step))
        imported = cq.importers.importStep(str(step)).val()
        check_solid(imported, name+' STEP roundtrip')
        roundtrip_delta = abs(volume(imported)-volume(shape))
        print(name, 'STEP volume delta', roundtrip_delta, 'relative', roundtrip_delta/volume(shape), flush=True)
        assert roundtrip_delta/volume(shape) < 1e-5
        bbox = shape.BoundingBox()
        shift = (p.plate_mm/2-(bbox.xmin+bbox.xmax)/2,
                 p.plate_mm/2-(bbox.ymin+bbox.ymax)/2, -bbox.zmin)
        print_shape = shape.translate(shift)
        mesh_info = export_mesh(print_shape, output/f'{name}_P1S.stl')
        bounds = np.asarray(mesh_info['bounds_mm'])
        assert np.all(bounds[0,:2] >= p.brim_mm-1e-3)
        assert np.all(bounds[1,:2]+p.brim_mm <= p.plate_mm+1e-3)
        assert bounds[0,2] > -1e-3 and bounds[1,2] <= p.plate_mm
        # World-space mesh is for assembly preview, not plate-centered printing.
        export_mesh(shape, output/f'{name}_Assembly.stl')
        report['parts'][name] = {**mesh_info, 'cad_valid': True, 'step_roundtrip_valid': True,
                                 'volume_mm3': volume(shape), 'step_roundtrip_volume_delta_mm3': roundtrip_delta, 'print_translation_mm': shift,
                                 'fits_256_with_5mm_brim': True}
        print(name, mesh_info['size_mm'], flush=True)
    assembly = cq.Assembly(name='Helmet_V7_Two_Piece')
    assembly.add(front, name='Front_Male', color=cq.Color(0.95,0.48,0.16))
    assembly.add(rear, name='Rear_Female', color=cq.Color(0.10,0.56,0.66))
    assembly.export(str(output/'Helmet_V7_Assembly.step'))
    reimport = cq.importers.importStep(str(output/'Helmet_V7_Assembly.step')).val()
    assert len(reimport.Solids()) == 2 and reimport.isValid()
    report['assembly_step_solids'] = len(reimport.Solids())
    (output/'validation_v7.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(output), 'interference_mm3': interference, 'joint_segments':len(joint_records)}), flush=True)
    return report


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=here/'results/road_helmet_v6_symmetric_centered/Road_Helmet_v6_Symmetric_Centered.step')
    parser.add_argument('--output', type=Path, default=here/'results/road_helmet_v7_split_P1S')
    parser.add_argument('--clearance', type=float, default=0.25, help='Per-side gap in mm')
    args = parser.parse_args()
    build(args.source, args.output, SplitParameters(side_clearance_mm=args.clearance))
