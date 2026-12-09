"""Design a helmet on feature-supported cross sections, with the unobserved crown left open in the head data."""
from pathlib import Path
import csv
import json
import shutil
import sys

import cadquery as cq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree,ConvexHull
import trimesh

from build_road_webcam import ring,radial,loft,vent_layout,MIRROR,RIM,closest_distances,write_profiles
from python_helmet_v8 import spline_wire
from split_print_v7 import check_solid,volume

HERE=Path(__file__).resolve().parent
OUT=HERE/'feature_only_design'
REFERENCE=HERE/'road_helmet_revision/Webcam/Webcam_Road_Helmet.step'
EARLIER=HERE/'face_preserved/gap_8/helmet_combined.step'

def fill_sparse_sectors(points,center):
    theta=np.arctan2(points[:,1]-center[1],points[:,0]);bins=np.floor((theta+np.pi)/(2*np.pi)*16).astype(int)%16
    coverage=np.bincount(bins,minlength=16)
    mirrored=points*[-1,1]
    target=np.floor((np.arctan2(mirrored[:,1]-center[1],mirrored[:,0])+np.pi)/(2*np.pi)*16).astype(int)%16
    return np.vstack([points,mirrored[coverage[target]<4]]),coverage.tolist()

def make_profiles(points,pad,rear_coverage=False,*,side_wall=7.5):
    last=77.
    levels=np.array([20.,RIM,31.,40.,49.,58.,67.,last])
    if rear_coverage:
        levels=np.r_[-2.,7.,14.,levels]
    nearby=cKDTree(points).query_ball_point(points,18,return_length=True)
    stable=points[(nearby>=5)|(points[:,2]<90)]
    top_data=float(stable[:,2].max())
    top=max(last+38.,top_data+30.)
    zones=[];fit=[];outer=[]
    for z in levels:
        band=stable[abs(stable[:,2]-z)<=10.]
        raw=band[:,:2]
        c=np.array([0.,((np.percentile(raw[:,1],4)+np.percentile(raw[:,1],96))*.5)])
        hull_input,counts=fill_sparse_sectors(raw,c)
        assert ConvexHull(hull_input).equations[:,:2].dot(c).max()<1e5
        fit.append(ring(c,radial(hull_input,c,pad),z))
        zones.append({'center_height_mm':float(z),'band_half_width_mm':10,'measured_tracks':len(band),
                      'measured_rear_tracks':int((band[:,1]>70).sum()),'observed_azimuth_bins':sum(n>=4 for n in counts),
                      'total_azimuth_bins':16,'feature_counts_by_bin':counts})
    last_ring=fit[-1];c0=last_ring[:,:2].mean(0);radius=np.linalg.norm(last_ring[:,:2]-c0,axis=1)
    ctop=np.array([0.,float(np.clip(np.median(stable[stable[:,2]>95,1]),-24.,30.))])
    if rear_coverage:
        # Treat the unobserved dome center as a CAD parameter, independent of the scan.
        ctop[1]+=20.
    for u in (.12,.24,.36,.48,.60,.70,.80,.88,.94,.98,1.):
        z=last+u*(top-last);c=c0+u*(ctop-c0)
        # A designed cap shrinks a supported ring. Upper tracks widen the cavity where
        # there are actual observations, but the peak of the old closed mesh is never used.
        cap=ring(c,radius*np.sqrt(max(.025,1-u*u)),z)
        observed=stable[abs(stable[:,2]-z)<=6,:2]
        if len(observed):
            augmented,_=fill_sparse_sectors(observed,c)
            angle=np.arctan2(augmented[:,1]-c[1],augmented[:,0]-c[0]);rad=np.linalg.norm(augmented-c,axis=1)
            expanded=augmented+np.c_[np.cos(angle),np.sin(angle)]*pad
            cap=ring(c,radial(np.vstack([cap[:,:2],expanded]),c,0),z)
        fit.append(cap)
    for cavity in fit:
        z=float(cavity[0,2]);
        if z<(7. if rear_coverage else RIM):continue
        u=np.clip((z-last)/(top-last),0,1);c=np.array([0.,cavity[:,1].mean()]);shape=np.vstack([cavity[:,:2],cavity[:,:2]*[-1,1]])
        ra=radial(shape,c,side_wall*np.sqrt(1.-u*u)+.4);ra=(ra+ra[MIRROR])/2
        outer.append(ring(c,ra,z+7.5*u))
    return fit,outer,stable,zones,{'last_supported_section_mm':last,'highest_cluster_supported_feature_mm':top_data,'cavity_design_top_mm':top,
                                   'cavity_design_center_y_mm':float(ctop[1]),
                                   'cap_policy':'Last supported section + at least 38 mm; clustered upper feature + 30 mm design allowance as in former D455 cap rule. This is CAD completion only.',
                                   'isolated_upper_tracks_excluded_from_fit':len(points)-len(stable)}

def triangulated_solid(body):
    # Temporary tessellation for numeric inside/outside tests on the CAD only.
    vertices,faces=body.tessellate(.12,.10)
    return trimesh.Trimesh(vertices=np.array([p.toTuple() for p in vertices]),faces=faces,process=True)

def rear_rim_height(y):
    u=np.clip((y-48.)/(112.-48.),0.,1.)
    return RIM-15.*u*u*(3.-2.*u)

def rear_rim_cutter(bounds):
    x=bounds.xmin-10.
    start=cq.Vector(x,bounds.ymin-10.,RIM)
    a=cq.Vector(x,48.,RIM)
    b=cq.Vector(x,112.,RIM-15.)
    end=cq.Vector(x,bounds.ymax+10.,RIM-15.)
    end_low=cq.Vector(x,end.y,bounds.zmin-10.)
    start_low=cq.Vector(x,start.y,end_low.z)
    rim=cq.Edge.makeBezier([a,cq.Vector(x,48.+64./3.,RIM),cq.Vector(x,112.-64./3.,RIM-15.),b])
    edges=[cq.Edge.makeLine(start,a),rim,cq.Edge.makeLine(b,end),cq.Edge.makeLine(end,end_low),
           cq.Edge.makeLine(end_low,start_low),cq.Edge.makeLine(start_low,start)]
    return cq.Solid.extrudeLinear(cq.Wire.assembleEdges(edges),[],(bounds.xlen+20.,0.,0.))

def build(pad,rear_coverage=False):
    output=HERE/'feature_rear_coverage' if rear_coverage else OUT
    output.mkdir(exist_ok=True)
    points=np.load(OUT/'features.npz')['cad'];inside,exterior,stable,zones,cap=make_profiles(points,pad,rear_coverage)
    fit=loft(inside,'observed-band cavity');outer=loft(exterior,'rounded exterior');body=outer.cut(fit);check_solid(body,'shell')
    if rear_coverage:
        body=body.cut(rear_rim_cutter(outer.BoundingBox()))
        check_solid(body,'sculpted posterior rim')
    min_height=rear_rim_height(stable[:,1]) if rear_coverage else RIM
    approved=stable[stable[:,2]>=min_height];ft=triangulated_solid(fit)
    signed=closest_distances(ft,approved);outside=int((signed>.3).sum())
    print('Fit points',len(approved),'outside >0.3mm',outside,'max',round(signed.max(),3),'cap',cap,flush=True)
    must_pass=(outside==0)
    if not must_pass:raise ValueError('Feature points outside generated cavity; increase sectional allowance')
    vents=vent_layout();cuts=[];max_z=outer.BoundingBox().zmax
    for name,p in vents.items():
        cutter=cq.Solid.extrudeLinear(spline_wire(p),[],(0,0,max_z-p[0,2]+10))
        amount=volume(body);body=body.cut(cutter);check_solid(body,name);delta=amount-volume(body);assert delta>1
        cuts.append({'name':name,'removed_mm3':delta});print(name,round(delta),flush=True)
    b=outer.BoundingBox()
    for y in (-62.,61.):
        plane=cq.Plane(origin=(b.xmin-10,y,RIM+15),xDir=(0,1,0),normal=(1,0,0))
        cutter=cq.Workplane(plane).slot2D(22.,4.).extrude(b.xlen+20).val();amount=volume(body);body=body.cut(cutter);check_solid(body,'strap');delta=amount-volume(body);assert delta>1
        cuts.append({'name':f'Strap_{y:g}_pair','removed_mm3':delta})
    m=triangulated_solid(body);assert m.is_watertight and m.euler_number==-26 and len(m.split())==1
    helmet_name='웹캠_후두부_확장_헬멧' if rear_coverage else '웹캠_관측단면_헬멧'
    parts=[(helmet_name,body)] if rear_coverage else [(helmet_name,body),('웹캠_설계_착용공간',fit),('웹캠_대칭_외형',outer)]
    for name,part in parts:
        target=output/f'{name}.step';cq.exporters.export(part,str(target))
        restored=cq.importers.importStep(str(target)).val();check_solid(restored,'export round trip')
        assert abs(volume(restored)-volume(part))/volume(part)<1e-5
    with (output/'설계단면_좌표.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['CAD_profile','section','point','x_mm','y_mm','z_mm'])
        for label,rings in [('CAD_fit',inside),('CAD_outer',exterior)]:
            for j,r in enumerate(rings):
                for i,p in enumerate(r):w.writerow([label,j,i,*p])
    result={'fit_points_above_rim':len(approved),'feature_points_outside_fit_over_0_3mm':outside,
            'feature_points_inside_material_over_0_3mm':int((closest_distances(m,approved)<-.3).sum()),
            'scope':'Point tests on observed tracks only. No clearance result on unobserved crown or behind gaps. No head surface was built.',
            'cap':cap,'design_section_radial_margin_mm':pad,'band_observations':zones,'cuts':cuts,'helmets_solid_roundtrip':True,
            'helmet_euler_characteristic':int(m.euler_number),'through_openings':14}
    if rear_coverage:
        result['additional_features_above_posterior_rim']=int((approved[:,2]<RIM).sum())
        result['rim_design']={'forward_z_mm':RIM,'rear_z_mm':RIM-15.,'transition_y_mm':[48.,112.]}
    (output/'설계검증.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['band_observations','cuts']},ensure_ascii=False),flush=True)

if __name__=='__main__':
    args=[arg for arg in sys.argv[1:] if arg!='--rear-coverage']
    build(float(args[0]) if args else 8.,'--rear-coverage' in sys.argv)
