"""Build a styled helmet BREP directly from section CSV, without SolidWorks.

All coordinates are mm. CadQuery/OpenCASCADE builds spline wires, ruled
lofts, cavity and opening cuts. STEP is a solid, not a wrapped STL mesh.
"""
from pathlib import Path
from dataclasses import dataclass, asdict
import argparse
import csv
import hashlib
import json
import time

import cadquery as cq
import numpy as np
from split_print_v7 import build as split_build, SplitParameters, check_solid, export_mesh, volume

APP = Path(__file__).resolve().parent
DEFAULT_INPUT = APP/'results/road_helmet_v6_symmetric_centered'


@dataclass
class HelmetParameters:
    vent_start_z_mm: float = 48.0
    strap_length_mm: float = 22.0
    strap_width_mm: float = 4.0
    strap_z_mm: float = 35.0
    strap_y_mm: tuple = (-48.0, 74.0)
    ruled: bool = True


def read_sections(path):
    groups = {}
    for r in csv.DictReader(path.open(encoding='utf-8-sig')):
        groups.setdefault(r['profile'], {}).setdefault(int(r['section']), []).append(r)
    result = {}
    for name, sections in groups.items():
        result[name] = [np.array([[float(r[k]) for k in ('x_mm','y_mm','z_mm')]
                       for r in sorted(rows, key=lambda r:int(r['point']))])
                       for _, rows in sorted(sections.items())]
    if not {'fit','outer'} <= result.keys():
        raise ValueError('CSV must contain fit and outer profiles')
    return result


def spline_wire(points):
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n < 8 or n % 4 or not np.isfinite(points).all():
        raise ValueError('Each ring needs finite points in four equal arcs')
    if np.ptp(points[:,2]) > 1e-5:
        raise ValueError('Section must be planar in XY')
    edges = [cq.Edge.makeSpline([cq.Vector(*points[i%n])
             for i in range(a*n//4, (a+1)*n//4+1)]) for a in range(4)]
    return cq.Wire.assembleEdges(edges)


def loft(rings, ruled=True):
    heights = [r[0,2] for r in rings]
    if len(rings)<2 or np.any(np.diff(heights)<=0):
        raise ValueError('Sections must have increasing Z heights')
    shape = cq.Solid.makeLoft([spline_wire(r) for r in rings], ruled=ruled)
    check_solid(shape, 'loft')
    return shape


def build(profile_folder, output, parameters=None, split=False, log=print):
    cfg = parameters or HelmetParameters()
    if not cfg.ruled:
        raise ValueError('Only the verified ruled loft is supported; smooth loft booleans failed validation')
    if not (cfg.strap_length_mm > cfg.strap_width_mm > 0):
        raise ValueError('Strap length must exceed its positive width')
    profile_folder, output = Path(profile_folder), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    sections = read_sections(profile_folder/'spline_sections.csv')
    log('Python CAD: outer and fit spline lofts')
    outer, fit = (loft(sections[k], cfg.ruled) for k in ('outer','fit'))
    b = outer.BoundingBox()
    cx = float(np.concatenate(sections['outer'])[:,0].min()+np.concatenate(sections['outer'])[:,0].max())/2
    design_file = profile_folder/'design_v6.json'
    if design_file.exists():
        cx = float(json.loads(design_file.read_text())['symmetry_x_mm'])
    reflected = outer.mirror('YZ', (cx,0,0))
    symmetry_error = volume(outer.cut(reflected,tol=1e-5))+volume(reflected.cut(outer,tol=1e-5))
    if symmetry_error > 1.0:
        raise ValueError(f'Exterior is not symmetric: difference={symmetry_error} mm3')
    body = outer.cut(fit)
    check_solid(body, 'cavity subtraction')
    for name, shape in [('Outer_Envelope_Python',outer),('Fit_Space_Python',fit),('Before_Openings_Python',body)]:
        cq.exporters.export(shape,str(output/f'{name}.step'))
    vents = {}
    for row in csv.DictReader((profile_folder/'vent_sections.csv').open(encoding='utf-8-sig')):
        vents.setdefault(row['name'],[]).append(row)
    cuts=[]
    for name, rows in sorted(vents.items()):
        points=[[float(r['x_mm']),float(r['y_mm']),cfg.vent_start_z_mm]
                for r in sorted(rows,key=lambda r:int(r['point']))]
        cutter=cq.Solid.extrudeLinear(spline_wire(points),[],(0,0,b.zmax-cfg.vent_start_z_mm+20))
        before=volume(body);body=body.cut(cutter);check_solid(body,name)
        removed=before-volume(body)
        if removed<=0:raise ValueError(f'No intersection for vent {name}')
        cuts.append({'feature':name,'removed_mm3':removed})
        log(f'Python CAD: {name}')
    for y in cfg.strap_y_mm:
        # Workplane local X is global Y; extrude through both lateral walls.
        plane=cq.Plane(origin=(b.xmin-10,y,cfg.strap_z_mm),xDir=(0,1,0),normal=(1,0,0))
        cutter=cq.Workplane(plane).slot2D(cfg.strap_length_mm,cfg.strap_width_mm).extrude(b.xlen+20).val()
        before=volume(body);body=body.cut(cutter);check_solid(body,'strap')
        removed=before-volume(body)
        if removed<=0:raise ValueError('Strap slot misses helmet')
        cuts.append({'feature':f'Strap_Y{y:g}','removed_mm3':removed})
    target=output/'Helmet_Python_v8.step'
    cq.exporters.export(body,str(target))
    restored=cq.importers.importStep(str(target)).val();check_solid(restored,'STEP roundtrip')
    delta=abs(volume(body)-volume(restored))/volume(body)
    if delta>1e-5:raise ValueError('STEP volume mismatch')
    mesh=export_mesh(body,output/'Helmet_Python_v8.stl')
    bounds=body.BoundingBox()
    report={'method':'section CSV -> four spline arcs -> OpenCASCADE loft -> Boolean cuts -> STEP',
            'solidworks_used':False,'input':str(profile_folder.resolve()),'parameters':asdict(cfg),
            'input_sha256':{n:hashlib.sha256((profile_folder/n).read_bytes()).hexdigest()
                            for n in ['spline_sections.csv','vent_sections.csv']},
            'fit_sections':len(sections['fit']),'outer_sections':len(sections['outer']),
            'fit_coordinates_unchanged':True,'symmetry_x_mm':cx,
            'outer_symmetry_difference_mm3':symmetry_error,'features':cuts,
            'valid_solid':True,'solid_count':len(body.Solids()),'volume_mm3':volume(body),
            'cad_conservative_bounds_mm':[bounds.xlen,bounds.ylen,bounds.zlen],
            'size_mm':mesh['size_mm'],
            'step_roundtrip_relative_volume_error':delta,'mesh':mesh,
            'build_seconds':time.monotonic()-start,
            'limitations':['Same input points do not imply identical SolidWorks loft surfaces.',
                          'Crown geometry is estimated in the upstream voxel pipeline.',
                          'No impact, retention, physical fit or print validation.']}
    (output/'validation_python_v8.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if split:
        log('Python CAD: male/female two-part split')
        split_build(target,output/'split_P1S',SplitParameters())
    log(f'Finished: {target}')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles',type=Path,default=DEFAULT_INPUT)
    parser.add_argument('--out',type=Path,default=APP/'results/road_helmet_v8_python')
    parser.add_argument('--split',action='store_true')
    args=parser.parse_args()
    build(args.profiles,args.out,HelmetParameters(),args.split)
