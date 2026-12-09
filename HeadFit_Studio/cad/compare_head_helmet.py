"""Compare the saved depth-camera STL, webcam cloud, completed head, and fitted CAD."""
from pathlib import Path
import hashlib
import json
import sys

import cv2 as cv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation
import trimesh
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'comparison_report';OUTPUT.mkdir(exist_ok=True)
LATEST=ROOT/'posterior_completion/delivery'
D455=ROOT/'comparison_inputs/d455_head_mm.stl'
HELMET=LATEST/'기존_헬멧생성기_실행'
SOURCE=LATEST/'두상_보완_헬멧생성기입력_mm.stl'
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})

def surface(filename):
    return trimesh.load_mesh(filename,process=True)

def poly(mesh):
    points=vtk.vtkPoints();points.SetData(numpy_to_vtk(np.asarray(mesh.vertices),deep=True))
    faces=vtk.vtkCellArray()
    faces.SetData(numpy_to_vtk(np.arange(0,3*(len(mesh.faces)+1),3,dtype=np.int64),deep=True),
                  numpy_to_vtk(np.asarray(mesh.faces,dtype=np.int64).ravel(),deep=True))
    p=vtk.vtkPolyData();p.SetPoints(points);p.SetPolys(faces)
    return p

def original_envelope(path=ROOT/'posterior_completion/head_field.npz'):
    with np.load(path) as z:
        field=z['field'];pitch=float(z['pitch']);origin=z['origin']
        volume=vtk.vtkImageData();volume.SetDimensions(*field.shape);volume.SetOrigin(*origin)
        volume.SetSpacing(pitch,pitch,pitch);volume.GetPointData().SetScalars(numpy_to_vtk(field.ravel(order='F'),deep=True))
    fly=vtk.vtkFlyingEdges3D();fly.SetInputData(volume);fly.SetValue(0,0);fly.Update()
    output=fly.GetOutput();m=trimesh.Trimesh(vtk_to_numpy(output.GetPoints().GetData()),vtk_to_numpy(output.GetPolys().GetConnectivityArray()).reshape(-1,3),process=True);m.fix_normals()
    return m

def draw_mesh(mesh, screen, depth, normals, width, height):
    image=np.full((height,width,3),(244,245,247),np.uint8)
    order=np.argsort(depth[mesh.faces].mean(axis=1))[::-1]
    faces=np.rint(screen[mesh.faces]).astype(np.int32)
    weights=.42+.58*np.maximum(normals@np.array([-.31,-.53,-.78]),0)
    for idx in order:
        fill=np.minimum(255,np.array([202,205,211])*weights[idx]).astype(int)
        cv.fillConvexPoly(image,faces[idx],tuple(int(c) for c in fill),lineType=cv.LINE_8)
    return image

def mesh_ortho(mesh, angle):
    # +Y up, +Z toward face. Center only for display, without registering or scaling.
    rr=Rotation.from_euler('y',angle,degrees=True)
    v=rr.apply(mesh.vertices-mesh.bounds.mean(axis=0))*[1,-1,-1]
    normal=rr.apply(np.array(mesh.face_normals,copy=True))*[1,-1,-1]
    return draw_mesh(mesh,v[:,:2]*1.45+[240,219],v[:,2],normal,480,438)

def points_render(screen, depths, colors=None, shape=(540,960)):
    height,width=shape;xy=np.rint(screen).astype(int);valid=(xy[:,0]>=0)&(xy[:,0]<width)&(xy[:,1]>=0)&(xy[:,1]<height)
    j=np.flatnonzero(valid);j=j[np.argsort(depths[j])];f=xy[j,1]*width+xy[j,0];_,k=np.unique(f,return_index=True);j=j[k];p=xy[j];x,y=p.T
    depth=np.zeros(shape,np.float32);depth[y,x]=depths[j];mask=depth!=0
    out=np.full((height,width,3),(244,245,247),np.uint8)
    if colors is None:
        # Same cloud displayed with depth shading. Nearest fill is only for display derivatives.
        nearest=ndi.distance_transform_edt(~mask,return_distances=False,return_indices=True)
        filled=ndi.gaussian_filter(depth[tuple(nearest)],1.35)
        gy,gx=np.gradient(filled);intensity=np.clip(177+42*(.7*gy+.3*gx),82,225)
        out[y,x]=np.rint(intensity[y,x,None]*np.array([.95,.97,1.])).astype(np.uint8)
    else:
        out[y,x]=colors[j]
    return out

def comparison(d455, initial, rgb, completed, envelope, K, before_smoothing):
    fig,axes=plt.subplots(2,3,figsize=(11.3,7),facecolor='white')
    for row,angle in enumerate([0,70]):
        r=Rotation.from_euler('y',angle,degrees=True)
        points=initial*np.array([1,-1,-1]);v=r.apply(points-(points.min(0)+points.max(0))*.5)*[1,-1,-1]
        panels=[mesh_ortho(d455,angle),points_render(v[:,:2]*1.45+[240,219],v[:,2],None,(438,480)),mesh_ortho(completed,angle)]
        for ax,im in zip(axes[row],panels):ax.imshow(im);ax.axis('off')
    for a,label in zip(axes[0],['D455 관측 STL','웹캠 초기 점군 / 무채색','웹캠 보완 STL']):a.set_title(label,fontsize=14,fontweight='bold')
    fig.subplots_adjust(left=.02,right=.98,top=.93,bottom=.02,hspace=.05,wspace=.025);fig.savefig(OUTPUT/'geometry_comparison.png',dpi=160);plt.close(fig)
    projection=initial@K.T;uv=projection[:,:2]/projection[:,2:]
    a=points_render(uv,initial[:,2],rgb);b=points_render(uv,initial[:,2])
    points=envelope.vertices;v=points@K.T;im=draw_mesh(envelope,v[:,:2]/v[:,2:],points[:,2],envelope.face_normals,960,540)
    bounds=(547,62,875,435);x,y,x2,y2=bounds
    fig,axes=plt.subplots(1,3,figsize=(11.3,4.15))
    for ax,img,title in zip(axes,[a,b,im],['초기 점군 / RGB','같은 점군 / 무채색','보완 STL / 무채색']):
        ax.imshow(img[y:y2,x:x2]);ax.set_title(title,fontsize=14,fontweight='bold');ax.axis('off')
    fig.subplots_adjust(left=.02,right=.98,top=.90,bottom=.01,wspace=.04);fig.savefig(OUTPUT/'same_view_face.png',dpi=165);plt.close(fig)
    # Compare actual surface depths along the same reference-camera rays. Restrict to the central face.
    xy=np.rint(uv).astype(int);roi=(xy[:,0]>=650)&(xy[:,0]<812)&(xy[:,1]>=215)&(xy[:,1]<383)
    ix=np.flatnonzero(roi);ix=ix[np.argsort(initial[ix,2])];_,keep=np.unique(xy[ix,1]*960+xy[ix,0],return_index=True);ix=ix[keep][::4]
    def trace(mesh):
        locator=vtk.vtkStaticCellLocator();locator.SetDataSet(poly(mesh));locator.BuildLocator()
        depths=[]
        for p in initial[ix]:
            t=vtk.reference(0.0);sub=vtk.reference(0);cell=vtk.reference(0);hit=[0.,0.,0.];pc=[0.,0.,0.]
            success=locator.IntersectWithLine([0.,0.,0.],(900*p/p[2]).tolist(),1e-5,t,hit,pc,sub,cell)
            depths.append(float(hit[2]) if success else np.nan)
        return np.asarray(depths)
    final=trace(envelope);prefilter=trace(before_smoothing)
    same=np.isfinite(final)&np.isfinite(prefilter)
    smoothing=abs(final[same]-prefilter[same]);old_vs_before=abs(prefilter[same]-initial[ix[same],2])
    diff=(final-initial[ix,2])[np.isfinite(final)];assert len(diff)>100
    return {'face_roi_reference_pixels':[650,215,812,383],'point_rays':len(ix),'intersections':len(diff),
            'signed_depth_change_median_mm':float(np.median(diff)),'abs_depth_change_median_mm':float(np.median(abs(diff))),
            'abs_depth_change_p95_mm':float(np.percentile(abs(diff),95)), 'same_ray_prefilter_and_final_count':int(same.sum()),
            'prefilter_vs_early_median_p95_mm':np.percentile(old_vs_before,[50,95]).tolist(),
            'smoothing_only_median_p95_mm':np.percentile(smoothing,[50,95]).tolist(),
            'scope':'Direct reference-camera coordinate comparison of outputs. Difference includes pose and depth re-estimation and completion. Conditional modeled mm, no independent ground truth.'}

def assess_fit(head, fit, shell, combined):
    implicit=vtk.vtkImplicitPolyDataDistance();implicit.SetInput(poly(fit))
    assert implicit.EvaluateFunction(fit.center_mass.tolist())<0
    rng=np.random.default_rng(20261208)
    points,_=trimesh.sample.sample_surface(head,36000,seed=rng)
    p=points[points[:,2]>=23]
    dist=-np.array([implicit.EvaluateFunction(v.tolist()) for v in p])
    material=vtk.vtkImplicitPolyDataDistance();material.SetInput(poly(combined))
    material_distance=np.array([material.EvaluateFunction(v.tolist()) for v in p])
    material_inside=material_distance<-.3
    outside=dist<0;bad=p[outside];negative=-dist[outside]
    fig,axs=plt.subplots(1,3,figsize=(11.8,4.05))
    legend=[]
    for ax,normal,level,dim,name in zip(axs,[[0,0,1],[0,0,1],[1,0,0]],[58,105,0],[(0,1),(0,1),(1,2)],['수평 Z=58 mm','수평 Z=105 mm','세로 X=0 mm']):
        for mesh,label,color in [(head,'입력 두상','#d4893b'),(fit,'착용 공간','#16867a'),(shell,'헬멧 외피','#27425f')]:
            origin=np.array(normal)*level;sec=mesh.section(plane_origin=origin,plane_normal=normal)
            if sec:
                for idx,curve in enumerate(sec.discrete):
                    line=ax.plot(curve[:,dim[0]],curve[:,dim[1]],lw=(1.3 if mesh is shell else 2.),c=color,label=label if idx==0 else None)
                    if ax is axs[0] and idx==0:legend.extend(line)
        ax.set_title(name,fontsize=12,fontweight='bold');ax.set_aspect('equal');ax.grid(alpha=.23);ax.set_xlabel('X (mm)' if dim[0]==0 else 'Y (mm)');ax.set_ylabel('Y (mm)' if dim[1]==1 else 'Z (mm)')
    fig.legend(handles=legend,loc='lower center',ncol=3,frameon=False,fontsize=10)
    fig.tight_layout(rect=[0,.08,1,1]);fig.savefig(OUTPUT/'cad_sections.png',dpi=175);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.45))
    for ax,dim,heading in zip(axs,[(0,2),(1,2)],['정면 투영','측면 투영']):
        ax.scatter(p[::3,dim[0]],p[::3,dim[1]],s=1.3,c='#9ca9b9',alpha=.28)
        if len(bad):
            v=ax.scatter(bad[:,dim[0]],bad[:,dim[1]],s=9,c=negative,cmap='YlOrRd',vmin=0,vmax=max(2.,float(negative.max())))
        ax.set(title=heading,xlabel='X (mm)' if dim[0]==0 else 'Y (mm), 음수는 얼굴 방향',ylabel='Z (mm)',aspect='equal');ax.grid(alpha=.2)
    fig.subplots_adjust(left=.09,right=.83,bottom=.16,top=.92,wspace=.27)
    if len(bad):fig.colorbar(v,cax=fig.add_axes([.865,.25,.019,.5]),label='착용 공간 바깥 거리 (mm)')
    fig.savefig(OUTPUT/'fit_outside_map.png',dpi=160);plt.close(fig)
    return {'surface_samples_in_design_band':len(p),'outside_count':int(outside.sum()),'outside_pct':float(outside.mean()*100),
            'inside_clearance_percentiles_mm':np.percentile(dist[~outside],[5,50,95]).tolist(),'outside_p95_mm':float(np.percentile(negative,95)) if len(negative) else 0.,
            'outside_max_mm':float(negative.max()) if len(negative) else 0.,'outside_z_range_mm':[float(bad[:,2].min()),float(bad[:,2].max())] if len(bad) else None,
            'combined_material_sample_count_beyond_0_3mm':int(material_inside.sum()),'combined_material_sample_pct_beyond_0_3mm':float(100*material_inside.mean()),
            'sample_scope':'Triangle-area samples from completed input upper surface, CAD z>=23. Closest signed distance to fit STL, includes lower cap distance. Outside means outside fitting solid, not automatically an intersection with material.'}

def main():
    d455=surface(D455);head=surface(SOURCE);ev=original_envelope();fit=surface(HELMET/'fit_space.stl');shell=surface(HELMET/'helmet_shell.stl')
    assert len(ev.faces)==len(head.faces) and head.is_watertight and fit.is_watertight
    assert np.allclose(ev.extents,head.extents,atol=.001)
    z=np.load(ROOT/'result/head_reconstruction/fused.npz');initial=z['points_reference_mm'];rgb=z['rgb']
    K=np.load(ROOT/'result/virtual_camera.npz')['K']
    before=original_envelope(OUTPUT/'before_smoothing.npz')
    resemblance=comparison(d455,initial,rgb,head,ev,K,before)
    cad_head=head.copy();cad_head.vertices=head.vertices[:,[0,2,1]]*[1.,-1.,1.]
    results=assess_fit(cad_head,fit,shell,surface(HELMET/'helmet_combined.stl'))
    manifest={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [D455,SOURCE,HELMET/'fit_space.stl',HELMET/'helmet_shell.stl',ROOT/'deliverables/head_partial_043542.ply']}
    report={'face_comparison':resemblance,'helmet_fit_sample':results,'d455_faces':len(d455.faces),'d455_watertight':d455.is_watertight,'d455_extents_design_axes_mm':d455.extents[[0,2,1]].tolist(),
            'webcam_head_faces':len(head.faces),'webcam_head_extents_design_axes_conditional_mm':cad_head.extents.tolist(),'fit_stl_extents_mm':fit.extents.tolist(),'shell_stl_extents_mm':shell.extents.tolist(),'sha256':manifest}
    (OUTPUT/'comparison_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
