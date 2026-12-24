"""Frozen evaluation packet. Do not use as training, retrieval or repair examples."""

from evals.workflow_cases import blender, js, reason


CASES = [
    blender("independent_detach",
            "Unparent obj while preserving its world matrix. Leave its old parent in the scene.",
            """assert obj.parent is None and parent in list(scene.objects)
assert obj.matrix_world == transform""",
            """world = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = world"""),
    blender("independent_destination",
            "Move obj's world origin to (1, -2, 5). Keep its parent and leave the parent unmoved.",
            """from mathutils import Vector
assert obj.parent == parent and tuple(parent.matrix_world.translation) == (0,3,4)
assert (obj.matrix_world.translation - Vector((1,-2,5))).length < 1e-5""",
            """world = obj.matrix_world.copy()
    world.translation = (1,-2,5)
    obj.matrix_world = world"""),
    blender("independent_tilt",
            "In XYZ Euler mode set local angles in degrees to (30, 0, -90). Preserve local location and scale.",
            """import math
assert obj.rotation_mode == 'XYZ'
assert all(abs(math.degrees(a)-b) < .001 for a,b in zip(obj.rotation_euler,(30,0,-90)))
assert tuple(obj.location) == (2,1,-1) and tuple(obj.scale) == (1,1,1)""",
            """from math import radians
    obj.rotation_mode = 'XYZ'
    obj.rotation_euler = (radians(30), 0, radians(-90))"""),
    blender("independent_locks",
            "Lock only X and Z for location, only Y for rotation and all three axes for scale on obj. Keep its transform.",
            """assert tuple(obj.lock_location) == (True,False,True)
assert tuple(obj.lock_rotation) == (False,True,False)
assert all(obj.lock_scale) and obj.matrix_world == transform""",
            """obj.lock_location = (True, False, True)
    obj.lock_rotation = (False, True, False)
    obj.lock_scale = (True, True, True)"""),
    blender("independent_lift",
            "Keyframe local Z location at -1 on frame 1 and 6 on frame 25. Keep local X and Y unchanged. Return to frame 1.",
            """assert scene.frame_current == 1 and obj.animation_data and obj.animation_data.action
for frame,z in [(25,6),(1,-1)]:
    scene.frame_set(frame)
    assert tuple(obj.location) == (2,1,z)""",
            """for frame,z in [(1,-1),(25,6)]:
        obj.location.z = z
        obj.keyframe_insert(data_path='location', index=2, frame=frame)
    scene.frame_set(1)"""),
    blender("independent_tracking",
            "Add a single Copy Location constraint to obj targeting its parent, copying only Z at 25% influence.",
            """assert len(obj.constraints) == 1
c = obj.constraints[0]
assert c.type == 'COPY_LOCATION' and c.target == parent and not c.mute
assert not c.use_x and not c.use_y and c.use_z and abs(c.influence-.25) < 1e-6""",
            """c = obj.constraints.new('COPY_LOCATION')
    c.target = obj.parent
    c.use_x = c.use_y = False
    c.use_z = True
    c.influence = .25"""),
    blender("independent_inset",
            "Add one unapplied Solidify modifier with thickness 0.08, centered on the surface and with rim fill disabled. Keep the shared mesh.",
            """assert len(obj.modifiers) == 1 and obj.data == twin.data == original
m = obj.modifiers[0]
assert m.type == 'SOLIDIFY' and abs(m.thickness-.08) < 1e-5
assert abs(m.offset) < 1e-6 and not m.use_rim""",
            """m = obj.modifiers.new('Shell','SOLIDIFY')
    m.thickness = .08
    m.offset = 0
    m.use_rim = False"""),
    blender("independent_smooth",
            "Enable smooth shading on exactly the two faces perpendicular to local Z on the shared cube mesh. Preserve geometry.",
            """assert obj.data == twin.data == original
assert [tuple(v.co) for v in original.vertices] == positions and len(original.polygons) == 6
assert sum(p.use_smooth for p in original.polygons) == 2
assert all(p.use_smooth == (abs(p.normal.z) > .99) for p in original.polygons)""",
            """for face in obj.data.polygons:
        face.use_smooth = abs(face.normal.z) > .99"""),
    blender("independent_weights",
            "Create vertex group Rim on obj. Assign weight 0.75 to every vertex with positive local Y and leave all other vertices out.",
            """group = obj.vertex_groups['Rim']
weights = {v.index:g.weight for v in obj.data.vertices for g in v.groups if g.group == group.index}
assert [tuple(v.co) for v in obj.data.vertices] == positions
assert weights == {i:.75 for i,p in enumerate(positions) if p[1]>0}""",
            """group = obj.vertex_groups.new(name='Rim')
    group.add([v.index for v in obj.data.vertices if v.co.y > 0], .75, 'REPLACE')"""),
    blender("independent_taper",
            "On the shared mesh halve local X coordinates only on the upper four vertices (local Z > 0). Preserve other coordinates and the object transform.",
            """assert obj.data == twin.data == original and obj.matrix_world == transform
assert [tuple(v.co) for v in original.vertices] == [(x/2 if z>0 else x,y,z) for x,y,z in positions]""",
            """for v in obj.data.vertices:
        if v.co.z > 0:
            v.co.x *= .5
    obj.data.update()"""),
    blender("independent_uv",
            "On obj's shared mesh add a UV map named Bake. Make it active for editing and rendering. Keep the existing UVMap.",
            """assert obj.data == twin.data == original
maps = original.uv_layers
assert sorted(maps.keys()) == ['Bake','UVMap']
assert maps.active.name == 'Bake' and maps['Bake'].active_render""",
            """maps = obj.data.uv_layers
    bake = maps.new(name='Bake')
    maps.active = bake
    bake.active_render = True"""),
    blender("independent_swatch",
            "Give the shared mesh one material named Plum, with viewport diffuse RGBA (0.4, 0.1, 0.6, 1) and viewport roughness 0.25.",
            """assert obj.data == twin.data == original and len(original.materials) == 1
m = original.materials[0]
assert m.name == 'Plum' and abs(m.roughness-.25)<1e-5
assert all(abs(a-b)<1e-5 for a,b in zip(m.diffuse_color,(.4,.1,.6,1)))""",
            """import bpy
    m = bpy.data.materials.new('Plum')
    m.diffuse_color = (.4,.1,.6,1)
    m.roughness = .25
    obj.data.materials.append(m)"""),
    blender("independent_metadata",
            "Set object custom properties batch_id to the string 007 and copies to integer 4. Put neither on the mesh nor on other objects.",
            """assert obj['batch_id'] == '007' and type(obj['copies']) is int and obj['copies'] == 4
for other in (obj.data,twin,parent):
    assert 'copies' not in other and 'batch_id' not in other""",
            """obj['batch_id'] = '007'
    obj['copies'] = 4"""),
    blender("independent_label",
            "Add a linked text object named Plate with body LOT 12, horizontally centered, extruded 0.02, at world location (0, 0, 3).",
            """o = scene.objects['Plate']
assert o.type == 'FONT' and o.data.body == 'LOT 12' and o.data.align_x == 'CENTER'
assert abs(o.data.extrude-.02) < 1e-5 and tuple(o.matrix_world.translation) == (0,0,3)""",
            """import bpy
    data = bpy.data.curves.new('Label','FONT')
    data.body = 'LOT 12'
    data.align_x = 'CENTER'
    data.extrude = .02
    label = bpy.data.objects.new('Plate',data)
    scene.collection.objects.link(label)
    label.location = (0,0,3)"""),
    blender("independent_guide",
            "Create and link an empty named Aim at obj's world origin. Use arrows display, size 1.5. Keep obj unmoved.",
            """o = scene.objects['Aim']
assert o.type == 'EMPTY' and o.empty_display_type == 'ARROWS' and abs(o.empty_display_size-1.5)<1e-5
assert (o.matrix_world.translation-transform.translation).length < 1e-5 and obj.matrix_world == transform
assert o != parent""",
            """import bpy
    o = bpy.data.objects.new('Aim',None)
    scene.collection.objects.link(o)
    o.empty_display_type = 'ARROWS'
    o.empty_display_size = 1.5
    o.location = obj.matrix_world.translation"""),
    blender("independent_path",
            "Create and link a 3D curve named Rail with one open POLY spline through local points (0,0,0), (2,1,0), (2,1,4) in order.",
            """o = scene.objects['Rail']
assert o.type == 'CURVE' and o.data.dimensions == '3D' and len(o.data.splines) == 1
s = o.data.splines[0]
assert s.type == 'POLY' and not s.use_cyclic_u
assert [tuple(p.co[:3]) for p in s.points] == [(0,0,0),(2,1,0),(2,1,4)]""",
            """import bpy
    data = bpy.data.curves.new('Path','CURVE')
    data.dimensions = '3D'
    spline = data.splines.new('POLY')
    spline.points.add(2)
    for p,co in zip(spline.points,[(0,0,0),(2,1,0),(2,1,4)]):
        p.co = (*co,1)
    scene.collection.objects.link(bpy.data.objects.new('Rail',data))"""),
    blender("independent_units",
            "Use metric scene units, millimeters for length, radians for angles and a unit scale of 0.001. Keep obj's transform.",
            """u = scene.unit_settings
assert u.system == 'METRIC' and u.length_unit == 'MILLIMETERS' and u.system_rotation == 'RADIANS'
assert abs(u.scale_length-.001) < 1e-7 and obj.matrix_world == transform""",
            """u = scene.unit_settings
    u.system = 'METRIC'
    u.length_unit = 'MILLIMETERS'
    u.system_rotation = 'RADIANS'
    u.scale_length = .001"""),
    blender("independent_region",
            "Enable the render border and crop output to it. Use normalized X range 0.1 to 0.8 and Y range 0.3 to 0.9.",
            """r = scene.render
assert r.use_border and r.use_crop_to_border
bounds = (r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y)
assert all(abs(a-b)<1e-5 for a,b in zip(bounds,(.1,.8,.3,.9)))""",
            """r = scene.render
    r.use_border = r.use_crop_to_border = True
    r.border_min_x, r.border_max_x = .1, .8
    r.border_min_y, r.border_max_y = .3, .9"""),
    blender("independent_passes",
            "On the first view layer enable depth, normal and object index passes. Set obj's pass index to 17, keeping the other cube at 0.",
            """layer = scene.view_layers[0]
assert layer.use_pass_z and layer.use_pass_normal and layer.use_pass_object_index
assert obj.pass_index == 17 and twin.pass_index == 0""",
            """layer = scene.view_layers[0]
    layer.use_pass_z = layer.use_pass_normal = layer.use_pass_object_index = True
    obj.pass_index = 17"""),
    blender("independent_preview",
            "Enable preview range 21 through 44, keeping the full animation range at 1 through 250. Move the playhead to frame 30.",
            """assert scene.use_preview_range and (scene.frame_preview_start,scene.frame_preview_end)==(21,44)
assert (scene.frame_start,scene.frame_end,scene.frame_current)==(1,250,30)""",
            """scene.use_preview_range = True
    scene.frame_preview_start = 21
    scene.frame_preview_end = 44
    scene.frame_set(30)"""),
]

CASES += [
    js("independent_runs",
       "runs(items) encoding consecutive equal strings as [string,count] pairs in order.",
       """check(runs([]),[]); check(runs(['']),[['',1]]);
check(runs(['x','x','X','x','','','']),[['x',2],['X',1],['x',1],['',3]]);""",
       """function runs(items) {
  const out=[];
  for (const s of items) {
    const last=out[out.length-1];
    if (last && last[0]===s) last[1]++;
    else out.push([s,1]);
  }
  return out;
}"""),
    js("independent_bands",
       "bands(values) returning consecutive integer ranges as inclusive [start,end] pairs. Input is sorted with no duplicates. Include singletons.",
       """check(bands([]),[]); check(bands([5]),[[5,5]]);
check(bands([-2,-1,0,2,4,5,6]),[[-2,0],[2,2],[4,6]]);""",
       """function bands(values) {
  const out=[];
  for (const v of values) {
    const current=out[out.length-1];
    if (current && current[1]+1===v) current[1]=v;
    else out.push([v,v]);
  }
  return out;
}"""),
    js("independent_zigzag",
       "weave(a,b) alternating elements from two arrays starting with a. Append the longer remainder. Return a new array and preserve inputs.",
       """const a=Object.freeze([0,false,null]), b=Object.freeze(['']);
check(weave(a,b),[0,'',false,null]); check(weave([2],[3,1,0]),[2,3,1,0]);
check(weave([],b),['']); check(weave(a,[])===a,false); check(weave([],[]),[]);""",
       """function weave(a,b) {
  const out=[];
  for (let i=0; i<Math.max(a.length,b.length); i++) {
    if (i<a.length) out.push(a[i]);
    if (i<b.length) out.push(b[i]);
  }
  return out;
}"""),
    js("independent_window",
       "peakSum(nums,k) returning the greatest sum of exactly k consecutive numbers. Positive k, integer array. Return null if too short.",
       """check(peakSum([],1),null); check(peakSum([1],2),null);
check(peakSum([-7,-2,-3,-9],2),-5); check(peakSum([1,8,2,9],2),11);
check(peakSum([5,-6],2),-1); check(peakSum([4,0,1],1),4);""",
       """function peakSum(nums,k) {
  if (nums.length<k) return null;
  let sum=0, best=-Infinity;
  for (let i=0;i<nums.length;i++) {
    sum+=nums[i];
    if (i>=k) sum-=nums[i-k];
    if (i>=k-1) best=Math.max(best,sum);
  }
  return best;
}"""),
    js("independent_median",
       "median(nums) for an array of numbers. Average the middle two for even lengths. Return null if empty. Leave nums unchanged.",
       """const a=Object.freeze([2,10,-4,1]);
check(median(a),1.5); check(median([11,11,2]),11);
check(median([]),null); check(median([-5]),-5); check(median([0,0]),0);""",
       """function median(nums) {
  if (!nums.length) return null;
  const a=[...nums].sort((x,y)=>x-y), i=Math.floor(a.length/2);
  return a.length%2?a[i]:(a[i-1]+a[i])/2;
}"""),
    js("independent_sparse",
       "filledIndexes(a) returning ascending numeric indexes of present array elements. Skip holes but keep explicit undefined values. Ignore extra properties.",
       """const a=[,undefined,,null,0]; a.label='X'; a['01']=4;
check(filledIndexes(a),[1,3,4]); check(filledIndexes(new Array(4)),[]);
check(filledIndexes([false,'']),[0,1]);""",
       """function filledIndexes(a) {
  const out=[];
  for(let i=0;i<a.length;i++) if(Object.hasOwn(a,i)) out.push(i);
  return out;
}"""),
    js("independent_fallback",
       "firstHit(fns) calling zero-argument functions in order until a result other than null or undefined. Return that result immediately, or null if none.",
       """const log=[];
check(firstHit([()=>{log.push(1)},()=>null,()=>{log.push(3);return false},()=>log.push(4)]),false);
check(log,[1,3]); check(firstHit([]),null); check(firstHit([()=>undefined]),null);
check(firstHit([()=>0,()=>1]),0); check(firstHit([()=>'']), '');""",
       """function firstHit(fns) {
  for (const fn of fns) {const x=fn(); if(x!=null) return x;}
  return null;
}"""),
    js("independent_once",
       "once(fn) returning a function that calls fn only on its first invocation, forwarding this and all arguments. Return the same result on later calls. Assume fn never throws.",
       """let count=0; const obj={x:4, f:once(function(a,b){count++; return [this.x,a,b]})};
check(count,0); const value=obj.f(1,2); check(value,[4,1,2]);
check(obj.f(3,4)===value,true); check(count,1);
const again=once(()=>{count++;return undefined}); check(again(),undefined); again(); check(count,2);""",
       """function once(fn) {
  let done=false,result;
  return function(...args) {
    if(!done) {done=true; result=fn.apply(this,args);}
    return result;
  };
}"""),
    js("independent_reverse",
       "invert(input) taking a Map of keys to values. Return a Map from each value to the array of its keys in insertion order. Keep the input unchanged.",
       """const token={}, src=new Map([['a',1],['b','1'],[0,1],['c',token],['d',{}]]);
const out=invert(src); check(out instanceof Map,true); check(out.size,4);
check(out.get(token),['c']); check(out.get(1),['a',0]); check(out.get('1'),['b']);
check([...src.keys()],['a','b',0,'c','d']); check(invert(new Map()),new Map());""",
       """function invert(input) {
  const out=new Map();
  for(const [k,v] of input) {
    if(!out.has(v)) out.set(v,[]);
    out.get(v).push(k);
  }
  return out;
}"""),
    js("independent_reshape",
       "transpose(rows) returning columns as arrays for a ragged array of arrays. Use null for missing positions up to the widest row. Keep inputs unchanged.",
       """const a=Object.freeze([Object.freeze([]),Object.freeze([0,false]),Object.freeze([''])]);
check(transpose(a),[[null,0,''],[null,false,null]]);
check(transpose([[],[]]),[]); check(transpose([]),[]); check(transpose([[1,2]]),[[1],[2]]);""",
       """function transpose(rows) {
  const width=rows.reduce((w,row)=>Math.max(w,row.length),0);
  return Array.from({length:width},(_,i)=>rows.map(r=>i<r.length?r[i]:null));
}"""),
    js("independent_navigation",
       "ancestors(nodes,id) for an array of {id,parent} with unique numeric IDs and null roots. Return ancestor IDs nearest first, excluding id. Stop before missing or repeated IDs, including cycles back to id.",
       """const n=[{id:0,parent:null},{id:1,parent:0},{id:2,parent:1},{id:3,parent:9}];
check(ancestors(n,2),[1,0]); check(ancestors(n,3),[]); check(ancestors(n,0),[]); check(ancestors(n,9),[]);
check(ancestors([{id:5,parent:6},{id:6,parent:5}],5),[6]);
check(ancestors([{id:2,parent:1},{id:1,parent:1}],2),[1]);""",
       """function ancestors(nodes,id) {
  const parents=new Map(nodes.map(n=>[n.id,n.parent])), seen=new Set([id]), out=[];
  let p=parents.get(id);
  while(parents.has(p) && !seen.has(p)) {out.push(p);seen.add(p);p=parents.get(p);}
  return out;
}"""),
    js("independent_nesting",
       "balanced(text) checking proper nesting and matching of (), [] and {}. Ignore all other characters. Return a boolean.",
       """check(balanced('a{b[c(d)]}'),true); check(balanced('([)]'),false); check(balanced(''),true);
check(balanced(')('),false); check(balanced('[[]'),false); check(balanced('{}a()'),true);""",
       """function balanced(text) {
  const stack=[], pairs={'(':')','[':']','{':'}'};
  for (const c of text) {
    if(pairs[c]) stack.push(pairs[c]);
    else if(')]}'.includes(c) && stack.pop()!==c) return false;
  }
  return stack.length===0;
}"""),
    js("independent_matches",
       "positions(text,needle) returning every zero-based starting index of a literal substring, including overlaps. ASCII inputs, case sensitive. Empty needle gives [].",
       """check(positions('aaaa','aa'),[0,1,2]); check(positions('a.A.a','.'),[1,3]);
check(positions('Aaaa','a'),[1,2,3]); check(positions('abc',''),[]); check(positions('x','xy'),[]);""",
       """function positions(text,needle) {
  const out=[];
  if(needle) for(let i=0;i<=text.length-needle.length;i++) if(text.startsWith(needle,i)) out.push(i);
  return out;
}"""),
    js("independent_markup",
       "escapeText(s) replacing every original &, < and > with &amp;, &lt; and &gt; respectively. Preserve all other characters.",
       """check(escapeText('&x<<>&'),'&amp;x&lt;&lt;&gt;&amp;');
check(escapeText('&lt;'),'&amp;lt;'); check(escapeText('"/=á'),'"/=á'); check(escapeText(''),'');""",
       "function escapeText(s) {return s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')}"),
    js("independent_indent",
       "indent(text,n) adding n spaces to the start of each nonempty line. Count whitespace-only lines as nonempty. Preserve LF and CRLF separators. n is a nonnegative integer.",
       r"""check(indent('a\r\n\r\n b\nc\n',2),'  a\r\n\r\n   b\n  c\n');
check(indent('\n \n',1),'\n  \n'); check(indent('',3),''); check(indent('a\nb',0),'a\nb');""",
       r"function indent(text,n) {return text.replace(/^[^\r\n]+/gm,s=>' '.repeat(n)+s)}"),
    js("independent_palette",
       "rgb(hex) converting a string exactly matching #RGB or #RRGGBB (hex digits, any case) to three decimal channel integers in an array. Expand short digits by duplication. Otherwise return null.",
       r"""check(rgb('#aF0'),[170,255,0]); check(rgb('#010fA0'),[1,15,160]);
for (const s of ['fff','#FFF0','#fff\n',' #fff','#12z','#12345678','']) check(rgb(s),null);""",
       """function rgb(hex) {
  if(!/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(hex)) return null;
  const s=hex.length===4?[...hex.slice(1)].map(x=>x+x).join(''):hex.slice(1);
  return s.match(/../g).map(p=>parseInt(p,16));
}"""),
    js("independent_line",
       "lineColumn(text,index) returning [line,column] of a zero-based cursor offset as one-based numbers. Count LF as the only newline. ASCII text, offsets from 0 through text.length.",
       r"""check(lineColumn('',0),[1,1]); check(lineColumn('ab\n\nc',2),[1,3]);
check(lineColumn('ab\n\nc',4),[3,1]); check(lineColumn('ab\n\nc',5),[3,2]); check(lineColumn('z\n',2),[2,1]);""",
       r"function lineColumn(text,index) {const lines=text.slice(0,index).split('\n');return [lines.length,lines.at(-1).length+1]}"),
    js("independent_moves",
       "move(items,from,to) returning a new array after moving the item at index from to final index to. Valid zero-based indices. Keep other items in order and leave input untouched.",
       """const a=Object.freeze(['b','a','b',0]);
check(move(a,0,3),['a','b',0,'b']); check(move(a,3,1),['b',0,'a','b']);
check(move(a,1,1),a); check(move(a,1,1)===a,false); check(move([['x'],[2]],1,0),[[2],['x']]);""",
       "function move(items,from,to) {const out=[...items];out.splice(to,0,out.splice(from,1)[0]);return out}"),
    js("independent_weekday",
       "nextWeekday(iso) taking a valid date string YYYY-MM-DD in years 2000 to 2099. Return the next strictly later Monday through Friday date in the same format, ignoring holidays.",
       """check(nextWeekday('2024-02-28'),'2024-02-29'); check(nextWeekday('2023-12-29'),'2024-01-01');
check(nextWeekday('2024-03-02'),'2024-03-04'); check(nextWeekday('2024-03-03'),'2024-03-04');
check(nextWeekday('2024-03-04'),'2024-03-05');""",
       """function nextWeekday(iso) {
  const d=new Date(iso+'T00:00:00Z');
  do { d.setUTCDate(d.getUTCDate()+1); } while([0,6].includes(d.getUTCDay()));
  return d.toISOString().slice(0,10);
}"""),
    js("independent_allocate",
       "splitUnits(total,n) dividing a nonnegative integer total among n positive-count slots as evenly as possible. Return n integers, giving any extra units to earlier slots first.",
       """check(splitUnits(14,4),[4,4,3,3]); check(splitUnits(2,5),[1,1,0,0,0]);
check(splitUnits(0,2),[0,0]); check(splitUnits(9,3),[3,3,3]); check(splitUnits(7,1),[7]);""",
       "function splitUnits(total,n) {return Array.from({length:n},(_,i)=>Math.floor(total/n)+(i<total%n?1:0))}"),
]

CASES += [
    reason("independent_mix",
           "An archive contains 42 files, each either 2 MB or 5 MB. Together they total 135 MB. How many are 5 MB?", "17"),
    reason("independent_sync",
           "Two status LEDs flash together at second 0, then every 12 and 18 seconds respectively. At what second do they first flash together again?", "36"),
    reason("independent_pairs",
           "Seven distinct plugins need every unordered pair tested once. Four different pairs are already tested. How many pairs remain?", "17"),
    reason("independent_cache",
           "An empty cache holds two keys. Hits refresh recency. On a miss insert the key, evicting the least recently used key if full. Count misses for A B A C A B B.", "4"),
    reason("independent_stack",
           "An initially empty stack pushes A, pushes B, pops, pushes C, pushes D, pops, then pops. Concatenate popped letters in order.", "BDC"),
    reason("independent_parking",
           "Slots 1 to 4 each contain one of J,K,L,M. K is immediately before J. M is last. L is before K. Give the four letters in slot order without spaces.", "LKJM"),
    reason("independent_symmetry",
           "A 5 by 7 grid has one-cell-wide borders on all four sides. Count the cells on the border, counting corners once.", "20"),
    reason("independent_ratio",
           "A 1600 by 900 image is scaled without cropping to width 640, preserving aspect ratio. How many pixels high is the result?", "360"),
    reason("independent_speed",
           "Machine A produces 4 items per minute and B produces 7 per minute. A works alone for 3 minutes, then both work for 5 more minutes. How many items total?", "67"),
    reason("independent_seats",
           "12 attendees sit in pairs at tables. Three attendees leave and nobody else arrives. With reseating, how many tables hold exactly two if you maximize full tables?", "4"),
    reason("independent_delta",
           "A file shrinks by 20 percent, then grows by 25 percent of its reduced size. It began at 240 KB. Give final KB as an integer.", "240"),
    reason("independent_parity",
           "Five lamps numbered 1 to 5 start off. Toggle all, then toggle even numbers, then toggle numbers greater than 3. Concatenate the numbers still on in ascending order.", "134"),
    reason("independent_languages",
           "Of the files, exactly one third are CSS. Half of the remaining files are JS. The other 28 are PHP. How many files are there?", "84"),
    reason("independent_route",
           "One-way roads take A to B in 6 minutes, A to C in 3, C to B in 2, B to D in 4 and C to D in 8. Give the fastest A to D route as concatenated letters including both endpoints.", "ACBD"),
    reason("independent_binary",
           "A feature code equals the sum of enabled flag weights. The only flags are A=1, B=2, C=4 and D=8. The code is 13. Give enabled letters in alphabetical order without spaces.", "ACD"),
    reason("independent_storage",
           "A disk is 60 percent full. Removing 45 GB brings it to 45 percent full. Give its capacity in whole GB.", "300"),
    reason("independent_votes",
           "Approval needs strictly more than two thirds of all 24 members. With 14 yes votes and no votes changing, how many additional yes votes are needed?", "3"),
    reason("independent_drift",
           "A slow clock advances 58 seconds per real minute. Starting exactly on time, after how many real minutes is it 5 minutes behind?", "150"),
    reason("independent_locator",
           "A matrix has 9 columns. Cells are numbered from 1 across each row, starting top left. Give the one-based row and column of cell 47 as row,column without spaces.", "6,2"),
    reason("independent_deduction",
           "Of builds A, B, C exactly one failed and the others passed. Consider three claims. A failed. B passed. C failed. Which failed build makes exactly one claim true? Give its letter or NONE if impossible.", "NONE"),
]
