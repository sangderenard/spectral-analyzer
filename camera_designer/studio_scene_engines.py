"""Project explicit room/stage volume contracts onto the shared native buffers."""
import copy
import numpy as np

# Release switch: worker processes import source anew; enable only after review.
# Enabled 2026-12-02 on the owner's review ("flip the switch only"): full metals in a group sent
# as Auto or Dielectric (Studio's default 'Dielectric where relevant') take the single-scatter GGX
# conductor with spectral F0. Measured on a gold room before enabling: consistently gold at
# every brightness (0.67:1:0.48 .. 0.79:1:0.49 raw 650:550:450 under a 0.50:1:0.80 lamp),
# where the legacy law left dim reflections untinted and mid tones at an impossible 0.001 red.
ADVANCED_CONDUCTOR_RUNTIME_ENABLED = True


def project_scene_engines(fixtures):
    ids=np.asarray(fixtures['material_ids'],np.int32).copy()
    pbr=np.asarray(fixtures['pbr'],np.float32).reshape(-1,16).copy()
    contract=fixtures.get('material_engines')
    if contract is None:return ids,pbr,None,None
    # Admission validates topology and coverage. Revalidate optical data here
    # before any buffer upload; one private native row per closed component
    # lets the region resolver detect simultaneous independent ownership.
    from .studio_optical_media import validate_optical_media
    volumes=contract['volumes'];required={r['material'] for r in volumes}
    check=pbr.copy()
    for m in required:check[m,5]=1;check[m,7]=0
    optics=validate_optical_media(contract['optical_media'],check,required) if required else {}
    rows=list(pbr);pairs=[];records=[]
    for volume in volumes:
        a,n,m=(volume[k] for k in ('start','count','material'))
        target=len(rows);row=pbr[m].copy();row[5]=1;row[7]=0;rows.append(row)
        ids[a:a+n]=target
        pairs.append(dict(start=a,count=n,positive=-1,negative=target))
        record=copy.deepcopy(optics[m]);record['material']=target;records.append(record)
    return ids,np.asarray(rows,np.float32),({'version':1,'ranges':pairs} if pairs else None),({'version':1,'materials':records} if records else None)


def advanced_surface_triangles(count):
    """One surface law for every Studio triangle: subject, stage and room.

    The Legacy engine is retired (owner, 2026-12-08). Engine groups still own
    closed dielectric volumes (project_scene_engines); the surface law no
    longer depends on which group a triangle belongs to.
    """
    if type(count) is not int or count<0:raise ValueError('surface triangle count must be a nonnegative integer')
    return np.full(count,ADVANCED_CONDUCTOR_RUNTIME_ENABLED,bool)
