#!/usr/bin/env python3
"""Prepare the CC BY Sintel adventurer from official high-detail geometry.

Requires Blender 5.2.1 LTS. The source meshes, game texture atlas and CC0 motion
library are independently pinned; no Mixamo, Unity or AI-Iris assets are used.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,struct,subprocess,sys,tempfile,urllib.request,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODEL='Sintel-adventurer.glb'
GAME_REV='292e28020b2a9d5cf9fed47746e8b8d4036a4a4c'
GAME_BASE=f'https://raw.githubusercontent.com/jonburesh/sintelgame/{GAME_REV}/'
GEOMETRY_URL='https://download.blender.org/durian/sintel_model_stage2.blend'
SOURCE_HASHES={
    "sintel_model_stage2.blend": "173c84bdabe1c61c85fe5059e8caa2826230a21a0e6489dfb85c90f10e980ae6",
    "sintelgame/lib/characters/sintel_rig_2.blend": "d98ec188ed191b803fa774392f90bb7e7b4c419aca6970ffe626b5b95c22f2d1",
    "sintelgame/LICENSE": "e5f0a5e9e76e90f486ea91393f523aa2aa1f0004b7908f2125d0e7365b8ee2ce",
    "sintelgame/lib/characters/textures/sintel_diff.png": "316d9b77d4fe7f07b90772fc6d0a91b88e8d78e2f08c36aaa81ba2f456184b15",
    "sintelgame/lib/characters/textures/sintel_nrm.png": "5a8a4e3a9df1830f2c09ff044a8d4f20d5649f423cb243f8d64cdeee0751464f",
    "sintelgame/lib/characters/textures/sintel_spec.png": "739ce5a51a5b69b9ac06c82e63a3a382639b05b6074c2d9b9e40af14230fcc90",
    "sintelgame/lib/characters/textures/sintel_eyeball_diff.png": "10530b69dcb76542e9c13a918758eb23758d3b7c8eee1ca15d09c8de65e0b406",
    "sintelgame/lib/characters/textures/eye_nrm2.png": "4fd6e6aafb7f984e1a702b32192ed8cbc766f078428f3390088308bd9bc291e1",
    "sintelgame/lib/characters/textures/sintel_hair1.png": "8bb1e8bfc0954fef0f6c4716977b2b3ebdc798f23f1de6b57406f9ff1b252f8b",
    "sintelgame/lib/characters/textures/sintel_hair2.png": "f8e56201fa99e55c78bb553bbf4ad220512fb3ff1e158f167945f11b4ff29906",
    "sintelgame/lib/characters/textures/sintel_hair3.png": "a653191fa56f424af0b59d6355a9b07d0647a3a6096db1c751836db9dc966622",
    "sintelgame/lib/characters/textures/eyelash.png": "249ca7bd7a96783e188c13dbdb7e20208c588431db0d978459e7427dcf1860bb"
}
PREPARED_SHA='cb8d5f2b383ff63d7f10e774ec7d384f32b191b8ddc1223b94f1b27bf769d0e4'
ANIMATION_URL='https://opengameart.org/sites/default/files/universal_animation_librarystandard.zip'
ANIMATION_SHA='18ff1a7215f4852b320203e8aaf02a1578b5c8eef9027fbaedfcedc7b85a3ac2'
ANIMATION_MEMBER='Animation Library[Standard]/Godot/AnimationLibrary_Godot_Standard.glb'
ANIMATION_GLB_SHA='1b7bf67866360665426bb99e4c71bd619f19b408453c24e30f0c3071601eee5c'
SUPPORT_POINT_INDICES=[(4, 15328), (4, 15360), (4, 15440), (6, 33225), (6, 33229), (6, 33245), (6, 33249), (6, 33253), (6, 33257), (6, 33261), (6, 33269), (6, 33273), (6, 33276), (6, 33279), (6, 33283), (6, 33286), (6, 33289), (6, 33611), (6, 33615), (6, 33618), (6, 33619), (6, 33655), (6, 33658), (6, 33674), (6, 33686), (6, 33689), (6, 33715), (6, 34021), (6, 34048), (6, 34051), (6, 34060), (6, 34068), (6, 34077), (6, 34080), (6, 34083), (6, 34113), (6, 34117), (6, 34118), (6, 34122), (6, 34166), (6, 34446), (6, 34450), (6, 34453), (6, 34456), (6, 34460), (6, 34463), (6, 34466), (6, 34474), (6, 34478), (6, 34482), (6, 34486), (6, 34490), (6, 34506), (6, 34522)]
SUPPORT_CANDIDATE_COUNT=11531
SUPPORT_ERROR_MM=0.572
SUPPORT_VALIDATION={
    "method": "Independent glTF accessor/interpolation/weighted-skin evaluation; actual full-model minima, disjoint training and holdout poses/directions.",
    "training_poses": 216,
    "training_normals": 25,
    "holdout_poses": 416,
    "holdout_normals": 32,
    "holdout_pose_directions": 13312,
    "random_multiaction_holdout_poses": 128,
    "measured_max_support_error_mm": 0.57161801709954,
    "acceptance_limit_mm": 3.0,
    "max_ground_normal_tilt_degrees": 45,
    "holdout_vertices_never_added": True,
    "candidate_filter": "bind-world Y < 0.65m; shin/foot/toe joint weight sum >= 0.95; leather/metal primitives; no gloves or torso."
}

def sha(data):return hashlib.sha256(data).hexdigest()
def require(value,message):
    if not value:raise ValueError(message)
def json_bytes(value):return (json.dumps(value,indent=2)+'\n').encode()

def foot_contact_contract(data,document):
    """Extract audited support vertices from the exact pinned runtime GLB.

    The index selection is recipe data from independent full-mesh pose/direction
    validation. Positions and weights are always decoded from this GLB, not
    copied from a separately scaled Blender mesh or reconstructed by bone names.
    """
    require(sha(data)==PREPARED_SHA,'Contact points require the exact prepared GLB')
    json_size=struct.unpack_from('<I',data,12)[0]
    binary=data[28+json_size:]
    formats={5121:('B',1),5123:('H',2),5125:('I',4),5126:('f',4)}
    widths={'VEC3':3,'VEC4':4,'MAT4':16}
    def value(index,vertex):
        accessor=document['accessors'][index]
        require('sparse' not in accessor,'Sparse support accessor is unsupported')
        view=document['bufferViews'][accessor['bufferView']]
        kind,size=formats[accessor['componentType']]
        count=widths[accessor['type']]
        stride=view.get('byteStride',count*size)
        offset=view.get('byteOffset',0)+accessor.get('byteOffset',0)+vertex*stride
        require(0<=vertex<accessor['count'],'Support vertex is out of bounds')
        row=list(struct.unpack_from('<'+kind*count,binary,offset))
        if accessor.get('normalized') and kind!='f':
            divisor=(1<<(size*8))-1
            row=[x/divisor for x in row]
        return row
    skin=document['skins'][0]
    names=[document['nodes'][i]['name'] for i in skin['joints']]
    mesh_node=next(i for i,n in enumerate(document['nodes']) if n.get('mesh')==0)
    points=[]
    for primitive_index,vertex_index in SUPPORT_POINT_INDICES:
        attributes=document['meshes'][0]['primitives'][primitive_index]['attributes']
        points.append(dict(primitive_index=primitive_index,vertex_index=vertex_index,position=value(attributes['POSITION'],vertex_index),joints=value(attributes['JOINTS_0'],vertex_index),weights=value(attributes['WEIGHTS_0'],vertex_index)))
    require(points and SUPPORT_CANDIDATE_COUNT>=len(points),'Support selection recipe is incomplete')
    return dict(schema=1,model_sha256=PREPARED_SHA,skin_index=0,mesh_index=0,mesh_node_index=mesh_node,joint_names=names,source_point_count=SUPPORT_CANDIDATE_COUNT,point_count=len(points),max_support_error_mm=SUPPORT_ERROR_MM,bind_cutoff_m=.65,max_ground_normal_tilt_degrees=45,spaces=dict(position='Exact glTF POSITION mesh-local coordinates, homogeneous w=1.',joints='Indices into the skin palette and joint_names, not glTF node indices.',weights='Exact original WEIGHTS_0 values.',world_position_formula='sum(weights[i] * bone_world[joints[i]] * inverse_bind[joints[i]] * vec4(position,1)); do not apply mesh_world or model scale a second time.'),validation=SUPPORT_VALIDATION,points=points)

def fetch(url,path,expected,local=None):
    if local:
        data=Path(local).read_bytes()
    else:
        with urllib.request.urlopen(url,timeout=120) as response:
            data=response.read(64*1024*1024+1)
    require(len(data)<=64*1024*1024,'Source exceeds 64 MiB: '+url)
    require(sha(data)==expected,'Source hash mismatch: '+url)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)

def publish(path,data):
    """Create an output atomically; preserve conflicting files and identical mtimes."""
    if path.exists():
        require(path.is_file() and path.read_bytes()==data,'Conflicting output preserved: '+str(path))
        return
    fd,temporary=tempfile.mkstemp(prefix='.myth-sintel-',suffix='.tmp',dir=path.parent)
    temporary=Path(temporary)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        try:
            if os.name=='nt':os.rename(temporary,path)
            else:os.link(temporary,path)
        except FileExistsError:
            require(path.is_file() and path.read_bytes()==data,'Conflicting output preserved: '+str(path))
    finally:temporary.unlink(missing_ok=True)

def worker(args):
    import bpy
    from mathutils import Matrix,Vector
    from mathutils.bvhtree import BVHTree
    require(bpy.app.version==(5,2,1),'Rebuild requires Blender 5.2.1 LTS')
    src=args.source_dir
    for name,expected in SOURCE_HASHES.items():
        require(sha((src/name).read_bytes())==expected,'Source hash mismatch: '+name)
    require(sha(args.animation_source.read_bytes())==ANIMATION_GLB_SHA,'Animation GLB hash mismatch')
    bpy.ops.wm.open_mainfile(filepath=str(src/'sintelgame/lib/characters/sintel_rig_2.blend'))
    scene=bpy.context.scene
    oldrig=bpy.data.objects['sintel_rig']; low=bpy.data.objects['sintel']
    oldrig.data.pose_position='REST'
    bpy.context.view_layer.update()
    # Align the public production mesh to the same character's game rest pose.
    # The 2010 model and game rig share the same anatomy. This transfer imports
    # only weights/atlas coordinates, never low-poly geometry into the final mesh.
    low.data=low.data.copy()
    low.data.transform(low.matrix_world)
    low.matrix_world=Matrix.Identity(4)
    for m in list(low.modifiers):low.modifiers.remove(m)
    low.parent=None
    low.animation_data_clear()
    low.name='AtlasWeightSource'
    with bpy.data.libraries.load(str(src/'sintel_model_stage2.blend'),link=False) as (a,b):
        b.objects=[n for n in a.objects if n.startswith('GEO-') and n not in ('GEO-lashes_TMP',)]
    meshes=[o for o in b.objects if o and o.type=='MESH']
    for o in meshes:scene.collection.objects.link(o)
    low_min=min(v.co.z for v in low.data.vertices); low_max=max(v.co.z for v in low.data.vertices)
    high_max=max((o.matrix_world@v.co).z for o in meshes for v in o.data.vertices)
    high_min=min((o.matrix_world@v.co).z for o in meshes for v in o.data.vertices)
    alignment=(low_max-low_min)/(high_max-high_min)
    offset=Vector((0,oldrig.matrix_world.translation.y,low_min-high_min*alignment))
    for o in meshes:
        # Production subdiv modifiers are not a game-time requirement. Base
        # topology retains separate straps, buckles, laces, armour and boots.
        for m in list(o.modifiers):o.modifiers.remove(m)
        o.data=o.data.copy()
        transform=Matrix.Translation(offset)@Matrix.Diagonal((alignment,alignment,alignment,1))@o.matrix_world
        o.data.transform(transform);o.matrix_world=Matrix.Identity(4);o.parent=None;o.animation_data_clear()
        for p in o.data.polygons:p.use_smooth=True

    # One clean, anatomical FK rig. Split/twist groups from the old Rigify rig
    # merge into their corresponding limb, retaining normalized four-weight skin.
    source_bones={'hips':'DEF-hips','spine':'DEF-spine','chest':'DEF-ribs','neck':'DEF-neck','head':'DEF-head'}
    parents={'hips':None,'spine':'hips','chest':'spine','neck':'chest','head':'neck'}
    for side in ('L','R'):
        for name,source,parent in (('shoulder','shoulder','chest'),('upperarm','upper_arm','shoulder'),('forearm','forearm','upperarm'),('hand','hand','forearm'),('thigh','thigh','hips'),('shin','shin','thigh'),('foot','foot','shin'),('toe','toe','foot')):
            key=f'{name}.{side}';source_bones[key]=f'DEF-{source}.{side}'+('.01' if name in ('upperarm','forearm','thigh','shin') else '')
            parents[key]=f'{parent}.{side}' if parent in ('shoulder','upperarm','forearm','thigh','shin','foot') else parent
        for finger in ('index','middle','ring','pinky','thumb'):
            for i in range(1,4):
                key=f'{finger}{i}.{side}'
                source_bones[key]=f'DEF-{("finger_" if finger!="thumb" else "")}{finger}.{i:02d}.{side}'+('.01' if i==1 else '')
                parents[key]=f'hand.{side}' if i==1 else f'{finger}{i-1}.{side}'
    ordered=list(source_bones)
    rest={n:oldrig.matrix_world@oldrig.data.bones[b].matrix_local for n,b in source_bones.items()}
    # Merge old group weights before transferring by nearest surface point.
    group_mapping={}
    for group in low.vertex_groups:
        name=group.name
        target=None
        if name in ('DEF_head','neck.02','DEF-head'):target='head' if name!='neck.02' else 'neck'
        for n,b in source_bones.items():
            if name==b or (b.endswith('.01') and name==b[:-3]+'.02'):target=n
        for side in ('L','R'):
            if name.startswith('DEF-palm.') and name.endswith('.'+side):target='hand.'+side
            if name in ('upper_arm.'+side,):target='upperarm.'+side
            if name.startswith('finger_') and name.endswith('.'+side):
                part=name.split('.')[0].replace('finger_','');idx=name.split('.')[1]
                if part in ('index','middle','ring','pinky'):target=f'{part}{int(idx)}.{side}'
            if name.startswith('DFM_necklace') or name=='necklace rear':target='chest'
        group_mapping[group.index]=target
    old_weights=[[(group_mapping.get(g.group),g.weight) for g in v.groups if group_mapping.get(g.group)] for v in low.data.vertices]
    for g in list(low.vertex_groups):low.vertex_groups.remove(g)
    for n in ordered:low.vertex_groups.new(name=n)
    for index,weights in enumerate(old_weights):
        merged={}
        for n,w in weights:merged[n]=merged.get(n,0)+w
        weights=sorted(merged.items(),key=lambda x:-x[1])[:4];total=sum(w for _,w in weights)
        if total<1e-8:weights=[('hips',1)];total=1
        for n,w in weights:low.vertex_groups[n].add([index],w/total,'REPLACE')
    # Source atlas contains the character's original 2K diffuse + normal maps.
    # Explicit surface classes keep eye/hair UVs away from the nearby skin.
    def source_subset(indices):
        duplicate=low.copy();duplicate.data=low.data.copy();scene.collection.objects.link(duplicate)
        import bmesh
        bm=bmesh.new();bm.from_mesh(duplicate.data)
        bmesh.ops.delete(bm,geom=[f for f in bm.faces if f.material_index not in indices],context='FACES')
        bm.to_mesh(duplicate.data);bm.free();duplicate.data.update()
        return duplicate
    subsets={'main':source_subset((0,5)),'hair':source_subset((2,3,4)),'eyes':source_subset((1,))}
    def barycentric(point,a,b,c):
        u=b-a;v=c-a;w=point-a;uu=u.dot(u);uv=u.dot(v);vv=v.dot(v);wu=w.dot(u);wv=w.dot(v);den=uu*vv-uv*uv
        if abs(den)<1e-14:return (1,0,0)
        s=(vv*wu-uv*wv)/den;t=(uu*wv-uv*wu)/den
        return (1-s-t,s,t)
    surface_data={}
    for key,reference in subsets.items():
        reference.data.calc_loop_triangles()
        triangles=list(reference.data.loop_triangles)
        tree=BVHTree.FromPolygons([v.co for v in reference.data.vertices],[t.vertices for t in triangles],all_triangles=True)
        surface_data[key]=(reference,triangles,tree)
    transfer_audit=[]
    for o in meshes:
        key='hair' if 'hair' in o.name else 'eyes' if 'eyeball' in o.name else 'main'
        reference,triangles,tree=surface_data[key]
        for group in list(o.vertex_groups):o.vertex_groups.remove(group)
        for name in ordered:o.vertex_groups.new(name=name)
        for vertex in o.data.vertices:
            nearest=tree.find_nearest(vertex.co);tri=triangles[nearest[2]];weights=barycentric(nearest[0],*(reference.data.vertices[i].co for i in tri.vertices));merged={}
            for index,w in zip(tri.vertices,weights):
                for influence in reference.data.vertices[index].groups:
                    n=reference.vertex_groups[influence.group].name;merged[n]=merged.get(n,0)+w*influence.weight
            strongest=sorted(merged.items(),key=lambda a:-a[1])[:4];total=sum(max(w,0) for _,w in strongest)
            require(total>1e-6,'Unweighted production vertex: '+o.name)
            for n,w in strongest:o.vertex_groups[n].add([vertex.index],max(w,0)/total,'REPLACE')
        for layer in list(o.data.uv_layers):o.data.uv_layers.remove(layer)
        uv=o.data.uv_layers.new(name='SintelAtlas')
        for polygon in o.data.polygons:
            center=sum((o.data.vertices[i].co for i in polygon.vertices),Vector())/len(polygon.vertices)
            for index in polygon.loop_indices:
                point=o.data.vertices[o.data.loops[index].vertex_index].co
                nearest=tree.find_nearest(point*.99999+center*.00001);tri=triangles[nearest[2]];weights=barycentric(nearest[0],*(reference.data.vertices[i].co for i in tri.vertices))
                uv.data[index].uv=sum((reference.data.uv_layers.active.data[i].uv*w for i,w in zip(tri.loops,weights)),Vector((0,0)))
        if key=='eyes':
            # The game version uses a different low-poly eye surface. Its UV
            # projection can miss the iris on the production eyeball sphere.
            # The original eye image has a centred iris; use a front-facing
            # projection for each sphere so the pupil follows the neutral gaze.
            centers={}
            for side in (-1,1):
                points=[v.co for v in o.data.vertices if (v.co.x<0)==(side<0)]
                center=Vector(tuple((min(p[i] for p in points)+max(p[i] for p in points))*.5 for i in range(3)))
                radius=(max(p.x for p in points)-min(p.x for p in points))*.5
                centers[side]=(center,radius)
            for loop in o.data.loops:
                point=o.data.vertices[loop.vertex_index].co;center,radius=centers[-1 if point.x<0 else 1]
                uv.data[loop.index].uv=(.5+(point.x-center.x)/(2*radius),.5+(point.z-center.z)/(2*radius))
        # Material slots use the same atlas and source classes. Eye and hair need
        # their own original texture UVs, transferred only from those surfaces.
        o.data.materials.clear()
        for mat in low.data.materials:o.data.materials.append(mat)
        distances=[]
        for polygon in o.data.polygons:
            center=sum((o.data.vertices[i].co for i in polygon.vertices),Vector())/len(polygon.vertices)
            nearest=tree.find_nearest(center)
            polygon.material_index=triangles[nearest[2]].material_index
            distances.append(nearest[3])
        # Armour is genuinely metal; the texture projection is kept, its PBR
        # response is separated from the surrounding cloth and leather.
        if any(part in o.name for part in ('shield','plates','buckle','rivets','knife')) and 'sheath' not in o.name:
            for polygon in o.data.polygons:polygon.material_index=5
        for v in o.data.vertices:
            influences=sorted([(g.group,g.weight) for g in v.groups],key=lambda a:-a[1])
            keep=influences[:4];total=sum(w for _,w in keep)
            if total>0:
                for i,_ in influences:o.vertex_groups[i].remove([v.index])
                for i,w in keep:o.vertex_groups[i].add([v.index],w/total,'REPLACE')
        transfer_audit.append(dict(mesh=o.name,vertices=len(o.data.vertices),triangles=sum(len(p.vertices)-2 for p in o.data.polygons),max_projection_distance_m=max(distances)/((low_max-low_min)/1.8),mean_projection_distance_m=sum(distances)/len(distances)/((low_max-low_min)/1.8)))

    def material(name,color,normal=None,rough=.8,metal=0,alpha=False):
        m=bpy.data.materials[name];m.use_nodes=True;m.node_tree.nodes.clear();nodes=m.node_tree.nodes;links=m.node_tree.links
        out=nodes.new('ShaderNodeOutputMaterial');pbr=nodes.new('ShaderNodeBsdfPrincipled');pbr.inputs['Roughness'].default_value=rough;pbr.inputs['Metallic'].default_value=metal
        tex=nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(src/'sintelgame/lib/characters/textures'/color),check_existing=False)
        links.new(tex.outputs['Color'],pbr.inputs['Base Color'])
        if normal:
            ntex=nodes.new('ShaderNodeTexImage');ntex.image=bpy.data.images.load(str(src/'sintelgame/lib/characters/textures'/normal),check_existing=False);ntex.image.colorspace_settings.name='Non-Color'
            normal_node=nodes.new('ShaderNodeNormalMap');links.new(ntex.outputs['Color'],normal_node.inputs['Color']);links.new(normal_node.outputs['Normal'],pbr.inputs['Normal'])
        if alpha:links.new(tex.outputs['Alpha'],pbr.inputs['Alpha']);m.surface_render_method='DITHERED'
        m.use_backface_culling=False;links.new(pbr.outputs['BSDF'],out.inputs['Surface'])
    material('sintel','sintel_diff.png','sintel_nrm.png',.79)
    material('sintel_metal','sintel_diff.png','sintel_nrm.png',.47,.7)
    material('sintel_eye','sintel_eyeball_diff.png','eye_nrm2.png',.24)
    for i in (1,2,3):material('sintel_hair'+str(i),'sintel_hair'+str(i)+'.png',rough=.86,alpha=True)
    surface_materials={}
    for label,roughness in [('Skin',.66),('Woven cloth',.9),('Worn leather',.68)]:
        m=bpy.data.materials['sintel'].copy();m.name='Sintel '+label
        next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED').inputs['Roughness'].default_value=roughness
        surface_materials[label]=m
    for o in meshes:
        label='Skin' if o.name=='GEO-body' else 'Woven cloth' if o.name=='GEO-shirt' else 'Worn leather'
        slot=len(o.data.materials);o.data.materials.append(surface_materials[label])
        if o.name not in ('GEO-eyeballs','GEO-hair_TMP'):
            for polygon in o.data.polygons:
                if polygon.material_index==0:polygon.material_index=slot
    # Build a clean rig in world-space source units, then apply one constant
    # root scale/origin for all clips. The physics controller owns translation.
    data=bpy.data.armatures.new('SintelAdventurerSkeleton');rig=bpy.data.objects.new('SintelAdventurer',data);scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active=rig;rig.select_set(True);bpy.ops.object.mode_set(mode='EDIT')
    for n in ordered:
        b=data.edit_bones.new(n);source=oldrig.data.bones[source_bones[n]]
        b.head=oldrig.matrix_world@source.head_local;b.tail=oldrig.matrix_world@source.tail_local;b.matrix=rest[n]
        if parents[n]:b.parent=data.edit_bones[parents[n]]
    bpy.ops.object.mode_set(mode='OBJECT')
    for o in meshes:
        o.parent=rig;m=o.modifiers.new('Sintel Skin','ARMATURE');m.object=rig
    scale=1.8/(low_max-low_min)
    root=bpy.data.objects.new('SintelMeters',None);scene.collection.objects.link(root);root.scale=(scale,)*3;root.location.z=-low_min*scale;rig.parent=root
    before=set(bpy.data.objects);bpy.ops.import_scene.gltf(filepath=str(args.animation_source));source_rig=next(o for o in set(bpy.data.objects)-before if o.type=='ARMATURE')
    def action_set(obj,action):
        obj.animation_data_create();obj.animation_data.action=action
        if action.slots:obj.animation_data.action_slot=action.slots[0]
        for t in obj.animation_data.nla_tracks:t.mute=True
    scene.render.fps=120
    action_set(source_rig,bpy.data.actions['A_TPose']);scene.frame_set(0);bpy.context.view_layer.update()
    reference={b.name:b.matrix.copy() for b in source_rig.pose.bones}
    mapping={'hips':'DEF-hips','spine':'DEF-spine.001','chest':'DEF-spine.003','neck':'DEF-neck','head':'DEF-head'}
    for side in ('L','R'):
        for n,s in [('shoulder','shoulder'),('upperarm','upper_arm'),('forearm','forearm'),('hand','hand'),('thigh','thigh'),('shin','shin'),('foot','foot'),('toe','toe')]:mapping[n+'.'+side]='DEF-'+s+'.'+side
        for f,s in [('index','f_index'),('middle','f_middle'),('ring','f_ring'),('pinky','f_pinky'),('thumb','thumb')]:
            for i in range(1,4):mapping[f'{f}{i}.{side}']=f'DEF-{s}.{i:02d}.{side}'
    ratio=(rest['thigh.L'].translation-rest['foot.L'].translation).length/(reference['DEF-thigh.L'].translation-reference['DEF-foot.L'].translation).length
    def pose(sample):
        for n in ordered:
            b=rig.pose.bones[n];parent=parents[n]
            kwargs=dict(parent_matrix=sample[parent],parent_matrix_local=rest[parent]) if parent else {}
            b.matrix_basis=b.bone.convert_local_to_pose(sample[n],rest[n],invert=True,**kwargs)
        bpy.context.view_layer.update()
    def feet_points():
        graph=bpy.context.evaluated_depsgraph_get();o=next(o for o in meshes if o.name=='GEO-boots');ev=o.evaluated_get(graph);mesh=ev.to_mesh();points=[ev.matrix_world@v.co for v in mesh.vertices];ev.to_mesh_clear()
        return points
    recipes=[('Idle','Idle_Loop',0,None),('Walking_A','Walk_Loop',0,None),('Running_A','Sprint_Loop',0,None),('Jump_Start','Jump_Start',0,.2),('Jump_Idle','Jump_Loop',0,None),('Jump_Land','Jump_Land',0,.8)]
    clips={};info=[];sole={};gait={}
    for name,source_clip,start,end in recipes:
        action=bpy.data.actions.get(source_clip)
        require(action is not None,'Missing UAL clip: '+source_clip)
        action_set(source_rig,action)
        end=end if end is not None else action.frame_range[1]/24
        duration=end-start;count=round(duration*120)+1;samples=[];source_feet=[];target_feet=[];sole_velocity=[];previous_boots=None
        for i in range(count):
            t=start+duration*i/(count-1);frame=t*24;scene.frame_set(math.floor(frame),subframe=frame%1);bpy.context.view_layer.update();sample={}
            for n in ordered:
                parent=parents[n];matrix=sample[parent]@rest[parent].inverted()@rest[n] if parent else rest[n].copy()
                s=mapping[n];delta=source_rig.pose.bones[s].matrix.to_quaternion()@reference[s].to_quaternion().inverted()
                matrix=Matrix.LocRotScale(matrix.translation,delta@rest[n].to_quaternion(),Vector((1,1,1)))
                if n=='hips':matrix.translation.z+=(source_rig.pose.bones['DEF-hips'].matrix.translation.z-reference['DEF-hips'].translation.z)*ratio
                sample[n]=matrix
            pose(sample)
            # Remove authored ballistic/root travel. The physical capsule alone
            # jumps/falls; the feet, knee bend and body articulation remain real.
            boots=feet_points();correction=(.04 if name=='Jump_Idle' else .002)-min(p.z for p in boots)
            for m in sample.values():m.translation.z+=correction/scale
            for point in boots:point.z+=correction
            dt=duration/(count-1)
            if previous_boots:
                values=[(a.y-b.y)/dt for a,b in zip(boots,previous_boots) if a.z<.025 and b.z<.025 and (a.y-b.y)/dt>.15]
                if values:values.sort();sole_velocity.append(values[len(values)//2])
            previous_boots=boots
            samples.append(sample)
            source_feet.append([list(source_rig.pose.bones['DEF-foot.'+s].matrix.translation) for s in ('L','R')])
            target_feet.append([list(root.matrix_world@sample['foot.'+s].translation) for s in ('L','R')])
            sole.setdefault(name,[]).append(correction)
        # Exact matching loop endpoints avoid a pop at wrap. UAL's authored
        # cycle phase is retained and the profile records its contact offset.
        if name in ('Idle','Walking_A','Running_A','Jump_Idle'):samples[-1]={n:m.copy() for n,m in samples[0].items()}
        clips[name]=(samples,duration)
        info.append(dict(name=name,source=source_clip,source_start_seconds=start,source_end_seconds=end,duration_seconds=duration,samples=count))
        if name in ('Walking_A','Running_A'):
            # Record ankle diagnostics separately from the actual boot-sole
            # contact measurement. Heel roll can make an ankle-based stride
            # estimate misleading, so runtime uses the sole measurement below.
            velocities=[];dt=duration/(count-1)
            for side in (0,1):
                z=[f[side][2] for f in target_feet];threshold=min(z)+(max(z)-min(z))*.25
                for i in range(1,count):
                    v=(target_feet[i][side][1]-target_feet[i-1][side][1])/dt
                    if z[i]<threshold and z[i-1]<threshold and v>.15:velocities.append(v)
            velocities.sort();speed=velocities[len(velocities)//2] if velocities else 0
            contact=min(range(count-1),key=lambda i:target_feet[i][0][2])/(count-1)
            gait[name]=dict(measured_stance_speed_mps=speed,meters_per_cycle=speed*duration,left_contact_phase=contact,stance_samples=len(velocities))
            gait[name]['source_ankle_trace']=source_feet
            gait[name]['target_ankle_trace']=target_feet
            sole_velocity.sort()
            if sole_velocity:
                gait[name]['sole_stance_speed_mps']=sole_velocity[len(sole_velocity)//2]
                gait[name]['sole_meters_per_cycle']=sole_velocity[len(sole_velocity)//2]*duration
                gait[name]['sole_stance_samples']=len(sole_velocity)
    keep=set(meshes+[rig,root])
    for o in list(bpy.data.objects):
        if o not in keep:bpy.data.objects.remove(o,do_unlink=True)
    for a in list(bpy.data.actions):bpy.data.actions.remove(a)
    # All parts share one rig and material atlas; preserve the full geometry in
    # one skinned mesh with multiple primitives instead of thirty scene nodes.
    bpy.ops.object.select_all(action='DESELECT')
    for o in meshes:o.select_set(True)
    bpy.context.view_layer.objects.active=next(o for o in meshes if o.name=='GEO-body')
    bpy.ops.object.join();meshes=[bpy.context.view_layer.objects.active];meshes[0].name='Sintel Outfit'
    keep=set(meshes+[rig,root])
    for name,(samples,duration) in clips.items():
        action=bpy.data.actions.new(name);action_set(rig,action)
        for i,sample in enumerate(samples):
            pose(sample);frame=duration*120*i/(len(samples)-1)
            for bone in rig.pose.bones:
                bone.rotation_mode='QUATERNION'
                for prop in ('location','rotation_quaternion','scale'):bone.keyframe_insert(data_path=prop,frame=frame)
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for c in bag.fcurves:
                        for k in c.keyframe_points:k.interpolation='LINEAR'
        rig.animation_data.action=None;track=rig.animation_data.nla_tracks.new();track.name=name;track.strips.new(name,0,action)
    for t in rig.animation_data.nla_tracks:t.mute=False
    scene.frame_set(0);scene.frame_start=0;scene.frame_end=200
    for unused_scene in list(bpy.data.scenes):
        if unused_scene!=scene:bpy.data.scenes.remove(unused_scene)
    for o in bpy.data.objects:o.select_set(o in keep)
    bpy.context.view_layer.objects.active=rig
    args.output_dir.mkdir(parents=True,exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(args.output_dir/MODEL),export_format='GLB',use_selection=True,export_animations=True,export_animation_mode='NLA_TRACKS',export_force_sampling=True,export_frame_range=False,export_nla_strips=True,export_optimize_animation_size=True,export_anim_single_armature=True,export_skins=True,export_all_influences=False,export_yup=True,export_cameras=False,export_lights=False,export_extras=False,export_image_format='AUTO',export_apply=False)
    model=args.output_dir/MODEL;data=model.read_bytes();json_size=struct.unpack_from('<I',data,12)[0];document=json.loads(data[20:20+json_size])
    document['asset']['copyright']='Sintel: copyright Blender Foundation | durian.blender.org. CC BY 3.0. Game adaptation Jonathan Buresh and contributors (MIT/CC BY 3.0); motion Quaternius / Gonzalo Furnier (CC0 1.0). Prepared for Myth Engine.'
    for m in document.get('materials',[]):
        if m.get('name','').startswith('sintel_hair'):m['alphaMode']='MASK';m['alphaCutoff']=.4
    encoded=json.dumps(document,separators=(',',':'),ensure_ascii=True).encode();encoded+=b' '*(-len(encoded)%4);binary=data[20+json_size:]
    model.write_bytes(struct.pack('<III',0x46546C67,2,20+len(encoded)+len(binary))+struct.pack('<II',len(encoded),0x4E4F534A)+encoded+binary)
    audit=dict(blender=bpy.app.version_string,blender_build=bpy.app.build_hash.decode(),geometry_alignment=alignment,geometry_offset=list(offset),scale=scale,joints=len(ordered),meshes=len(meshes),triangles=sum(t['triangles'] for t in transfer_audit),transfers=transfer_audit,retarget_map=mapping,retarget_ratio=ratio,clips=info,gait=gait,sole_correction_m={n:[min(v),max(v)] for n,v in sole.items()})
    (args.output_dir/'preparation-audit.json').write_bytes(json_bytes(audit))
    print(json.dumps({'output':str(args.output_dir/MODEL),'audit':audit},indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,help='Optional offline cache containing sintel_model_stage2.blend and sintelgame/ files')
    parser.add_argument('--animation-archive',type=Path,help='Optional hash-pinned offline UAL Standard ZIP')
    parser.add_argument('--animation-source',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--blender',type=Path,help='Blender 5.2.1 executable')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'examples/assets/characters/sintel-adventurer')
    parser.add_argument('--blender-worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
    if args.blender_worker:
        worker(args)
        return
    require(args.blender and args.blender.is_file(),'Pass --blender with a Blender 5.2.1 executable')
    with tempfile.TemporaryDirectory(prefix='myth-sintel-') as temporary:
        scratch=Path(temporary)
        sources=scratch/'sources'
        source_urls={name:GEOMETRY_URL if name=='sintel_model_stage2.blend' else GAME_BASE+name.removeprefix('sintelgame/') for name in SOURCE_HASHES}
        for name,expected in SOURCE_HASHES.items():
            fetch(source_urls[name],sources/name,expected,args.source_dir/name if args.source_dir else None)
        archive=scratch/'animations.zip'
        fetch(ANIMATION_URL,archive,ANIMATION_SHA,args.animation_archive)
        animation=scratch/'AnimationLibrary.glb'
        with zipfile.ZipFile(archive) as bundle:
            animation.write_bytes(bundle.read(ANIMATION_MEMBER))
            animation_license=bundle.read('Animation Library[Standard]/License.txt')
        require(sha(animation.read_bytes())==ANIMATION_GLB_SHA,'Animation GLB hash mismatch')
        prepared=scratch/'prepared'
        subprocess.run([str(args.blender),'--background','--factory-startup','--disable-autoexec','--python-exit-code','1','--python',str(Path(__file__).resolve()),'--','--blender-worker','--source-dir',str(sources),'--animation-source',str(animation),'--output-dir',str(prepared)],check=True)
        data=(prepared/MODEL).read_bytes()
        require(PREPARED_SHA and sha(data)==PREPARED_SHA,'Prepared GLB hash mismatch; preserve the pinned asset')
        length=struct.unpack_from('<I',data,12)[0]
        document=json.loads(data[20:20+length])
        audit=json.loads((prepared/'preparation-audit.json').read_text(encoding='utf-8'))
        gait=audit['gait']
        contact=foot_contact_contract(data,document)
        (prepared/'foot-contact.json').write_bytes(json_bytes(contact))
        primitive_count=sum(len(m['primitives']) for m in document['meshes'])
        profile=dict(name='Sintel Adventurer',scale=1.0,height_m=1.8,up_axis='+Y',forward_axis='+Z',verification=dict(skin_mesh_count=primitive_count,bone_count=len(document['skins'][0]['joints']),mesh_count=primitive_count,gltf_mesh_count=len(document['meshes'])),clips=dict(idle='Idle',walk='Walking_A',run='Running_A',jump_start='Jump_Start',airborne='Jump_Idle',land='Jump_Land'),durations_seconds={a['name']:max(document['accessors'][s['input']]['max'][0] for s in a['samplers']) for a in document['animations']},animation=dict(walk_meters_per_cycle=gait['Walking_A']['sole_meters_per_cycle'],run_meters_per_cycle=gait['Running_A']['sole_meters_per_cycle'],walk_phase_offset=gait['Walking_A']['left_contact_phase'],run_phase_offset=gait['Running_A']['left_contact_phase'],takeoff_seconds=.2,landing_min_seconds=.3,landing_max_seconds=.5))
        (prepared/'character-profile.json').write_bytes(json_bytes(profile))
        (prepared/'LICENSE-GAME.txt').write_bytes((sources/'sintelgame/LICENSE').read_bytes())
        (prepared/'LICENSE-ANIMATIONS.txt').write_bytes(animation_license)
        notice='''Sintel Adventurer — asset attribution and license notice

Original Sintel character and production geometry:
© copyright Blender Foundation | durian.blender.org
Sintel character art by the Durian team, including Angela Guenette, Ben Dansie
and Nathan Vegdahl. Character concept by David Revoy.
https://durian.blender.org/sharing/
https://durian.blender.org/production/background-character-sprint-details/
https://download.blender.org/durian/sintel_model_stage2.blend
Creative Commons Attribution 3.0 Unported (CC BY 3.0):
https://creativecommons.org/licenses/by/3.0/
https://creativecommons.org/licenses/by/3.0/legalcode

Same-character game texture atlas and rest rig / weights:
Sintel The Game, Jonathan Buresh and contributors.
https://github.com/jonburesh/sintelgame
Game revision: '''+GAME_REV+'''
The game repository publishes its adaptation under MIT. The original Sintel
artwork retains its CC BY 3.0 attribution. LICENSE-GAME.txt preserves the full
game license; this notice preserves the original artwork attribution.

Motion source:
Quaternius Universal Animation Library Standard, with animation work credited
by its creator to Gonzalo Furnier. CC0 1.0 Universal.
https://quaternius.com/packs/universalanimationlibrary.html
https://opengameart.org/content/universal-animation-library
https://creativecommons.org/publicdomain/zero/1.0/
The original motion notice is retained in LICENSE-ANIMATIONS.txt.

Myth preparation changes: high-detail production geometry retained; its original
subdivision modifiers omitted; game atlas UV/skin weights transferred by nearest
surface interpolation; normalized strongest four weights; clean 51-joint FK rig;
T-pose calibrated retarget of six motion clips; 120 Hz animation baking; in-place
motion and grounded sole correction with 2 mm margin; effective takeoff/recovery
trims; 1.8 m scale; centred eye projection;
cloth, leather, skin and metal PBR roughness separation; cutout hair; one mesh
with eight material primitives; removal of source cameras/lights/UI/game scenes.
These preparation changes are offered under CC BY 3.0 with the same attribution.
No endorsement by Blender Foundation or the original authors is implied.

'''
        (prepared/'LICENSE.txt').write_text(notice,encoding='utf-8')
        readme=f'''# Sintel adventurer

The CedarCrossing showcase's clothed, booted adventurer uses **Sintel** by the
Blender Foundation's Durian team, published under **CC BY 3.0**. It keeps the
official production model's gloves, boots, shoulder armour, leather straps,
corset, buckles, pouch, necklace and sheathed knife. This is an older authored
film/game character with a stylized face, not a scanned AAA human.

**© copyright Blender Foundation | durian.blender.org**

The geometry comes directly from the [official production file]({GEOMETRY_URL}).
The same character's [open game adaptation](https://github.com/jonburesh/sintelgame/tree/{GAME_REV})
provides its 2K skin/clothing colour and normal atlas, eye images, cutout hair
images and rest-pose rig weights. The game publishes its adaptation under MIT;
original artwork attribution is retained. See `LICENSE.txt`, `LICENSE-GAME.txt`
and `asset-lock.json` for exact sources, licensing and changes.

The six clips come from the creator's **CC0 Universal Animation Library**:
[Quaternius](https://quaternius.com/packs/universalanimationlibrary.html), also
[on OpenGameArt](https://opengameart.org/content/universal-animation-library).
The creator credits Gonzalo Furnier for animation work. The original motion
license is in `LICENSE-ANIMATIONS.txt`.

`{MODEL}` is self-contained: **{len(data):,} bytes**, SHA-256
`{PREPARED_SHA}`. It has one glTF mesh/skin, **51 joints, 66,504 triangles,
eight material primitives and seven embedded PNG images**. Myth creates one
skinned render mesh per primitive, so the profile's runtime mesh counts are 8;
its glTF mesh count is recorded separately. No external URI or required glTF
extension is needed. Runtime scale is **1**, **+Y up / +Z forward**, about
**1.8 m** tall, grounded soles have a 2 mm preparation margin above Y=0. The
capsule alone owns world travel.

| Runtime clip | CC0 source interval | Duration |
| --- | --- | --- |
| Idle | Idle_Loop, full | 2.5 s |
| Walking_A | Walk_Loop, full | 1.333333 s |
| Running_A | Sprint_Loop, full | 0.666667 s |
| Jump_Start | Jump_Start, 0–0.2 s | 0.2 s |
| Jump_Idle | Jump_Loop, full | 2.5 s |
| Jump_Land | Jump_Land, 0–0.8 s | 0.8 s |

Takeoff preserves the actual extension then tuck: source knee angle is about
74° at 0, 145° at 0.1 s and 69° at 0.2 s, matching the airborne loop's 70°.
It plays at 1x for 0.2 s. Landing retains contact, compression and recovery;
the 0.8–1.2667 s nearly stationary tail is removed. The profile allows 0.3–0.5 s
of runtime recovery. Source vertical jump travel is removed, retaining limb
articulation; this prevents a second motion authority competing with collision.

The profile records actual retargeted boot-sole stance measurements: walk
**{gait['Walking_A']['sole_meters_per_cycle']:.6f} m/cycle**, run
**{gait['Running_A']['sole_meters_per_cycle']:.6f} m/cycle**. At 4.2 m/s the run
has about {120*4.2/gait['Running_A']['sole_meters_per_cycle']:.0f} steps/min. Both clips keep authored contact phases; runtime blends
them using a shared gait phase. All clips are baked/exported at 120 Hz to
constrain contact error under actual glTF interpolation. All loop endpoints
are matched exactly. There is no claim of runtime foot IK or production-quality
hand/face animation.

`foot-contact.json` contains **{len(contact['points'])} actual boot support
vertices**, extracted from the exact GLB's POSITION/JOINTS_0/WEIGHTS_0 accessors.
Its model hash, skin/joint ordering and mesh-space contract are explicit. These
points let the presentation layer measure the already blended, evaluated pose
and correct only the model wrapper's visual Y. Controller placement, collision,
streaming and camera authority remain independent.

The support candidates are {contact['source_point_count']:,} lower-leg/boot
vertices below 0.65 m in the bind pose with at least 95% shin/foot/toe weight,
restricted to leather/metal. This excludes hands and torso while retaining the
upper shin armour. Selection uses 216 training poses and 25 ground-normal
directions. Independent, disjoint holdout uses 416 poses and 32 directions
(13,312 combinations), including 128 randomized six-action mixtures, through
45° slope. The maximum miss against all 96,599 rendered vertices is
{SUPPORT_VALIDATION['measured_max_support_error_mm']:.6f} mm; the contract rounds
its error allowance upward to **{SUPPORT_ERROR_MM:.3f} mm**. This is sampled
coverage, not a mathematical bound for arbitrary edits or poses. Runtime must
reject a model/skin/joint mismatch. The points are measurements of visual
surface contact, not additional physics colliders.

The high-detail model's atlas/weights are transferred from the same-character
game mesh using nearest-triangle barycentric interpolation. Texture projection
can retain local seams at close range; it does not restore the film's original
full-resolution material set. Eye UVs are explicitly centred on the original
brown iris. Skin, cloth, worn leather, metal and cutout hair have distinct PBR
responses. No low-poly game geometry substitutes for the production mesh.

Rebuild with Python's standard library and **Blender 5.2.1 LTS**:

```powershell
python scripts/prepare-terrain-showcase-sintel.py --blender "<Blender 5.2.1 executable>"
```

The script downloads only pinned public sources, validates every source hash,
extracts one known animation ZIP member, exports to a temporary directory, checks
the GLB hash, then publishes the complete package without replacing conflicting
files. Identical outputs retain their mtimes. Offline rebuild accepts
`--source-dir <cache> --animation-archive <UAL Standard zip>`, with the same hash
checks. `--output-dir` selects a separate destination. The cache layout mirrors
`asset-lock.json` source paths (`sintel_model_stage2.blend` and `sintelgame/`).

Preparation and CPU checks validate the asset contract. Acceptance additionally
requires Myth's actual importer, materials, animation, native controls and GPU
screenshots; those are recorded with the showcase validation, not inferred here.
'''
        (prepared/'README.md').write_text(readme,encoding='utf-8')
        outputs=[MODEL,'preparation-audit.json','character-profile.json','foot-contact.json','LICENSE.txt','LICENSE-GAME.txt','LICENSE-ANIMATIONS.txt','README.md']
        lock=dict(schema=1,license='CC-BY-3.0 AND MIT AND CC0-1.0',creators=['Blender Foundation / Durian team','Angela Guenette','Ben Dansie','Nathan Vegdahl','David Revoy','Jonathan Buresh and Sintel The Game contributors','Quaternius','Gonzalo Furnier (motion pack credit)'],sources=[dict(path=name,url=source_urls[name],sha256=expected,bytes=(sources/name).stat().st_size) for name,expected in SOURCE_HASHES.items()]+[dict(path='universal_animation_librarystandard.zip',url=ANIMATION_URL,sha256=ANIMATION_SHA,bytes=archive.stat().st_size,member=ANIMATION_MEMBER,member_sha256=ANIMATION_GLB_SHA)],outputs=[dict(file=name,sha256=sha((prepared/name).read_bytes()),bytes=(prepared/name).stat().st_size) for name in outputs],recipe=audit)
        (prepared/'asset-lock.json').write_bytes(json_bytes(lock));outputs.append('asset-lock.json')
        for name in outputs:
            target=args.output_dir/name
            require(not target.exists() or target.is_file() and target.read_bytes()==(prepared/name).read_bytes(),'Conflicting output preserved: '+str(target))
        args.output_dir.mkdir(parents=True,exist_ok=True)
        for name in outputs:publish(args.output_dir/name,(prepared/name).read_bytes())
        print(json.dumps(dict(output=str(args.output_dir/MODEL),bytes=len(data),sha256=sha(data)),indent=2))
if __name__=='__main__':main()
