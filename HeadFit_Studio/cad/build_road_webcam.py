"""Build the lower, bilateral road helmet on the front-preserving webcam head."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import cadquery as cq
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import ConvexHull
import trimesh
import vtk

from compare_head_helmet import poly

HERE=Path(__file__).resolve().parent
WORK=HERE/'road_helmet_revision';WORK.mkdir(exist_ok=True)
OUT=WORK/'Webcam';OUT.mkdir(exist_ok=True)
STYLE=HERE/'results/road_helmet_v6_symmetric_centered'
SOURCE=HERE/'face_preserved/앞면보존_두상_mm.stl'
FIELD=HERE/'face_preserved/gap_8/distance_field.npz'
from python_helmet_v8 import spline_wire
from split_print_v7 import check_solid, volume

COUNT=40
ANGLES=np.arange(COUNT)*2*np.pi/COUNT
RAYS=np.c_[np.cos(ANGLES),np.sin(ANGLES)]
MIRROR=(COUNT//2-np.arange(COUNT))%COUNT
RIM=23.

def head_cad():
    m=trimesh.load_mesh(SOURCE,process=True);m.vertices=m.vertices[:,[0,2,1]]*[1.,-1.,1.]
    return m

def radial(points,center,pad):
    equations=ConvexHull(points).equations
    distance=-(equations[:,:2]@center+equations[:,2]);assert distance.min()>-.1
    slope=RAYS@equations[:,:2].T
    lengths=np.min(np.where(slope>1e-10,distance/np.maximum(slope,1e-10),np.inf),axis=1)
    rounded=gaussian_filter1d(lengths,.6,mode='wrap')
    return np.maximum(lengths,rounded)+pad

def ring(center,radius,z):
    return np.c_[center+RAYS*radius[:,None],np.full(COUNT,z)]

def profiles(head,clearance):
    stored=np.load(FIELD);field=stored['field'];origin=stored['origin'];pitch=float(stored['pitch'])
    top=float(head.bounds[1,2]+clearance+1.0); shoulder=top-32
    heights=np.unique(np.r_[20.,RIM,np.arange(30.,shoulder,7.5),shoulder,shoulder+8,shoulder+16,shoulder+23,shoulder+28,top-1.1,top])
    xx,yy=np.indices(field.shape[:2]);xy=np.c_[xx.ravel(),yy.ravel()];coords=xy*pitch+origin[:2]
    levels={}
    for z in heights:
        values=map_coordinates(field,np.vstack([xy.T,np.full(len(xy),(z-origin[2])/pitch)]).astype(float),order=1).reshape(field.shape[:2])
        mask=np.uint8(values<=clearance)
        contours,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
        if contours:
            contour=max(contours,key=cv.contourArea).reshape(-1,2)
            if len(contour)>=4:
                boundary=contour[:,::-1]*pitch+origin[:2]
                center=(boundary.min(0)+boundary.max(0))/2
                hull=ConvexHull(boundary)
                if np.max(hull.equations[:,:2]@center+hull.equations[:,2])>0:
                    center=boundary[hull.vertices].mean(0)
                levels[z]=(boundary,center,radial(boundary,center,1.65))
    _,center_shoulder,rad_shoulder=levels[shoulder]
    top_slice=head.vertices[head.vertices[:,2]>head.bounds[1,2]-5.,:2]
    top_center=np.median(top_slice,axis=0)
    fit=[];outer=[]
    for z in heights:
        u=np.clip((z-shoulder)/(top-shoulder),0,1)
        if z<shoulder:
            _,c,r=levels[z];base=ring(c,r,z)
        else:
            # Round the final shoulder with an elliptical arc. Enlarge it wherever
            # the scanned offset outline is farther out at the same height.
            c=(1-u)*center_shoulder+u*top_center
            rad=rad_shoulder*np.sqrt(max(1-u*u,0.013))
            arc=ring(c,rad,z)
            if z in levels and z<top:
                boundary,_,_=levels[z]
                base=ring(c,radial(np.vstack([arc[:,:2],boundary]),c,.75),z)
            else:
                base=arc
        fit.append(base)
        if z<RIM:continue
        # Symmetric envelope: include the cavity and its reflection. Keep the cavity
        # fitted to the measured head instead of making the two inner sides identical.
        center=np.array([0.,c[1]])
        shape=np.vstack([base[:,:2],base[:,:2]*[-1,1]])
        lateral=7.5*np.sqrt(max(0.,1-u*u))
        rad=radial(shape,center,lateral+.35);rad=(rad+rad[MIRROR])/2
        outer.append(ring(center,rad,z+7.5*u))
    return fit,outer,top

def write_profiles(fit,outer,vents):
    with (OUT/'spline_sections.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['profile','section','point','x_mm','y_mm','z_mm'])
        for key,rows in [('fit',fit),('outer',outer)]:
            for j,s in enumerate(rows):
                for i,p in enumerate(s):w.writerow([key,j,i,*p])
    with (OUT/'vent_sections.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['name','point','x_mm','y_mm','z_mm'])
        for key,p in vents.items():
            for j,xyz in enumerate(p):w.writerow([key,j,*xyz])

def vent_layout():
    rows=list(csv.DictReader((STYLE/'vent_sections.csv').open(encoding='utf-8-sig')))
    c=json.loads((STYLE/'design_v6.json').read_text())['symmetry_x_mm']
    output={}
    for i in range(1,6):
        group=sorted((r for r in rows if r['name']==f'Vent_{i}_R'),key=lambda r:int(r['point']))
        p=np.array([[float(r['x_mm'])-c,float(r['y_mm'])-19.,60.] for r in group])
        output[f'Vent_{i}_R']=p
        output[f'Vent_{i}_L']=p[(-np.arange(len(p)))%len(p)]*[-1,1,1]
    return output

def loft(rows,label):
    body=cq.Solid.makeLoft([spline_wire(r) for r in rows],ruled=True)
    check_solid(body,label)
    return body

def closest_distances(mesh,points):
    calculator=vtk.vtkImplicitPolyDataDistance();calculator.SetInput(poly(mesh))
    return np.array([calculator.EvaluateFunction(p.tolist()) for p in points])

def save_shape(name,body):
    step=OUT/f'{name}.step';stl=OUT/f'{name}.stl'
    cq.exporters.export(body,str(step));cq.exporters.export(body,str(stl),tolerance=.12,angularTolerance=.10)
    restore=cq.importers.importStep(str(step)).val();check_solid(restore,name+' STEP reimport')
    assert abs(volume(body)-volume(restore))/volume(body)<1e-5
    mesh=trimesh.load_mesh(stl,process=True)
    assert mesh.is_watertight and mesh.is_volume and len(mesh.split())==1
    return mesh

def build(clearance):
    h=head_cad();fit_rows,outer_rows,top=profiles(h,clearance);vents=vent_layout()
    write_profiles(fit_rows,outer_rows,vents)
    fit=loft(fit_rows,'fit');outer=loft(outer_rows,'outer')
    print('Lofts built',len(fit_rows),len(outer_rows),flush=True)
    body=outer.cut(fit);check_solid(body,'cavity')
    fit_mesh=save_shape('Webcam_Fit_Space',fit)
    outer_mesh=save_shape('Webcam_Symmetric_Outside',outer)
    # Measure bilateral agreement on the exported BREP surfaces in addition to exact profile matching.
    outer_p,_=trimesh.sample.sample_surface(outer_mesh,5000,seed=20261208)
    mirror_dist=abs(closest_distances(outer_mesh,outer_p*[-1,1,1]));assert np.percentile(mirror_dist,99)<.25
    starts=[];s=outer.BoundingBox()
    for name,p in vents.items():
        cutter=cq.Solid.extrudeLinear(spline_wire(p),[],(0,0,s.zmax-p[0,2]+8))
        before=volume(body);body=body.cut(cutter);check_solid(body,name)
        removed=before-volume(body);assert removed>1
        starts.append({'feature':name,'removed_mm3':removed});print(name,round(removed),flush=True)
    for y in (-62.,61.):
        plane=cq.Plane(origin=(s.xmin-10,y,RIM+15),xDir=(0,1,0),normal=(1,0,0))
        cutter=cq.Workplane(plane).slot2D(22.,4.).extrude(s.xlen+20).val()
        before=volume(body);body=body.cut(cutter);check_solid(body,'strap');removed=before-volume(body);assert removed>1
        starts.append({'feature':f'Strap_Y{y:g}_pair','removed_mm3':removed});print(starts[-1],flush=True)
    helmet=save_shape('Webcam_Road_Helmet',body)
    print('Mesh Euler number',helmet.euler_number,flush=True)
    assert (2-helmet.euler_number)//2==14, 'Expected ten vents and four separate strap slots'
    points=np.vstack([h.vertices,h.triangles_center]);points=points[points[:,2]>=RIM]
    material=closest_distances(helmet,points)
    fit_dist=closest_distances(fit_mesh,points)
    result={'design':'Bilateral outer envelope; asymmetric fit; rounded crown shoulder; old mirrored vent layout; four 22×4 mm strap slots',
            'source_head_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'rim_mm':RIM,'fit_clearance_input_mm':clearance,
            'head_top_mm':float(h.bounds[1,2]),'fit_top_mm':fit.BoundingBox().zmax,'helmet_outer_top_mm':s.zmax,
            'exact_mirror_plane_x_mm':0,'mirror_surface_p99_tessellated_mm':float(np.percentile(mirror_dist,99)),
            'outer_sections':len(outer_rows),'vent_openings':10,'strap_openings':4,'euler_characteristic':helmet.euler_number,
            'step_and_stl_roundtrip_valid':True,'cuts':starts,'head_samples_above_rim':len(points),
            'head_samples_inside_helmet_material_0_3_mm':int((material<-.3).sum()),
            'head_samples_outside_fit_0_3_mm':int((fit_dist>.3).sum()),'max_sample_escape_mm':float(fit_dist.max()),
            'minimum_sampled_distance_from_material_mm':float(material.min())}
    (OUT/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    build(float(sys.argv[1]) if len(sys.argv)>1 else 8.)
