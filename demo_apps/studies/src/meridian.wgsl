// Meridian · an open-air gallery carved from honey limestone.
// The same model supplies camera hits, penumbrae and the pool reflection.
@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4<f32>(in.position.xy, 0.5, 1.0);
    out.world_position = vec3<f32>(in.position.xy, 0.0);
    return out;
}

fn merBox(v:vec3<f32>, b:vec3<f32>) -> f32 {
    let q=abs(v)-b;
    return length(max(q,vec3<f32>(0.))) + min(0., max(max(q.x,q.y),q.z));
}

fn merMin(a:vec2<f32>,b:vec2<f32>) -> vec2<f32> {
    return select(b,a,a.x<b.x);
}

fn merStone(p:vec3<f32>,t:f32) -> vec2<f32> {
    // Disc cut right through the wall, with a bevel at both lips.
    let gate=p-vec3<f32>(0.,3.45,1.7);
    let ring=length(gate.xy);
    let wall=max(merBox(gate,vec3<f32>(10.,5.,.54)),2.66-ring)-.025;
    var h=vec2<f32>(wall,1.);
    let trim=length(vec2<f32>(ring-2.83,gate.z+.56))-.031;
    h=merMin(h,vec2<f32>(trim,4.));

    // Narrow brass rail and a floating vermilion sun over the dais.
    let moon=p-vec3<f32>(0.,2.87+.18*sin(t),-.41);
    h=merMin(h,vec2<f32>(length(moon)-.97,3.));
    let a=.26+.38*sin(t);
    let plane=vec2<f32>(moon.y*cos(a)-moon.x*sin(a),moon.y*sin(a)+moon.x*cos(a));
    let arm=length(vec2<f32>(length(vec2<f32>(plane.y,moon.z))-1.39,plane.x))-.032;
    h=merMin(h,vec2<f32>(arm,4.));
    let orbitPoint=vec3<f32>(plane.y,plane.x,moon.z);
    let planet=length(orbitPoint-vec3<f32>(cos(t+2.7)*1.39,0.,sin(t+2.7)*1.39))-.137;
    h=merMin(h,vec2<f32>(planet,4.));
    let tier=clamp(round(((p.z+3.65)*.42+(p.y-.12)*.128)/.192784),0.,9.);
    // Distance to the nearest nosing on the rake and its neighbours.
    var stepBox=20.;
    for (var k=-1;k<=1;k++) {
        let j=clamp(tier+f32(k),0.,9.);
        let startZ=-3.86+j*.42;
        let v=vec3<f32>(abs(p.x)-1.7,p.y-.15-.128*j,startZ-p.z);
        stepBox=min(stepBox,length(max(v,vec3<f32>(0.)))+min(0.,max(v.x,max(v.y,v.z))));
    }
    let slab=merBox(p-vec3<f32>(0.,.365,3.25),vec3<f32>(1.7,.937,2.91));
    h=merMin(h,vec2<f32>(min(slab,max(stepBox,p.z-.45))-.012,2.));
    let side=abs(p.x)-5.78;
    let base=merBox(vec3<f32>(side,p.y,p.z),vec3<f32>(2.06,.22,12.));
    h=merMin(h,vec2<f32>(base,2.));
    let z=p.z-1.9*clamp(round(p.z/1.9),-6.,0.);
    let pillar=merBox(vec3<f32>(abs(p.x)-4.57,p.y-4.4,z),vec3<f32>(.46,4.4,.32))-.026;
    let lintel=merBox(vec3<f32>(abs(p.x)-4.57,p.y-7.44,p.z+4.8),vec3<f32>(.66,.6,6.1));
    h=merMin(h,vec2<f32>(min(pillar,lintel),1.));
    return h;
}

fn merNormal(p:vec3<f32>,t:f32) -> vec3<f32> {
    let e=vec2<f32>(.002,-.002);
    return normalize(e.xyy*merStone(p+e.xyy,t).x + e.yyx*merStone(p+e.yyx,t).x +
                     e.yxy*merStone(p+e.yxy,t).x + e.xxx*merStone(p+e.xxx,t).x);
}
fn merShadow(p:vec3<f32>,light:vec3<f32>,t:f32) -> f32 {
    var d=.024;
    var result=1.;
    for(var j=0;j<45;j++) {
        let h=merStone(p+light*d,t).x;
        result=min(result,22.*h/d);
        d+=clamp(h,.007,1.8);
        if(d>16. || result<.001){ break; }
    }
    return smoothstep(.0,1.,result);
}
fn merCast(o:vec3<f32>,d:vec3<f32>,t:f32,limit:f32) -> vec2<f32> {
    var dist=.02;
    for(var j=0;j<90;j++) {
        let point=o+d*dist;
        let h=merStone(point,t);
        if(h.x<.0004+dist*.00012){return vec2<f32>(dist,h.y);}
        dist+=h.x*.91;
        if(dist>=limit || point.z>7. || point.y>9.2) {break;}
    }
    return vec2<f32>(limit,0.);
}

fn merHash(v:vec2<f32>) -> f32 {
    var q=fract(v.xyx*vec3<f32>(.1031,.103,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
fn merNoise(v:vec2<f32>) -> f32 {
    let p=floor(v);
    let f=fract(v);
    let w=f*f*(3.-2.*f);
    return mix(mix(merHash(p),merHash(p+vec2<f32>(1.,0.)),w.x),
               mix(merHash(p+vec2<f32>(0.,1.)),merHash(p+1.),w.x),w.y);
}

fn merSky(d:vec3<f32>,sun:vec3<f32>) -> vec3<f32> {
    let zenith=smoothstep(-.078,.228,d.y);
    let air=mix(vec3<f32>(1.32,.85,.49),vec3<f32>(.004,.134,.28),pow(zenith,.41));
    let layer=merNoise(vec2<f32>(d.x*5.,7.))*.068 + .012 * merNoise(d.xy*92.);
    let dunes=mix(vec3<f32>(.92,.406,.215),vec3<f32>(1.52,.83,.51),smoothstep(-.13,.035,d.y));
    let sky=mix(dunes,air,smoothstep(layer-.065,layer-.062,d.y));
    return sky+vec3<f32>(2.,1.2,.53)*pow(max(0.,dot(d,sun)),18.);
}

fn merShade(o:vec3<f32>,d:vec3<f32>,sun:vec3<f32>,t:f32,hit:vec2<f32>) -> vec3<f32> {
    if(hit.y==0.) {return merSky(d,sun);}
    let p=o+d*hit.x;
    let n=merNormal(p,t);
    let oriented=select(p.xy,select(p.yz,p.xz,abs(n.y)>.65),abs(n.z)<.65);
    let strata=merNoise(oriented*vec2<f32>(1.5,14.))-.5;
    let grain=merNoise(oriented*95.);
    let vein=merNoise(oriented*vec2<f32>(4.,38.)+strata*2.);
    let sediment=.87 + strata*.14 + grain*.21 + vein*.06;
    var albedo=vec3<f32>(.72,.299,.13)*sediment;
    if(hit.y==2.){albedo=vec3<f32>(.73,.49,.33)*sediment;}
    let sculpture=hit.y==3.;
    let brass=hit.y==4.;
    if(sculpture){albedo=vec3<f32>(.72,.005,.001)*(.99+.025*grain);}
    if(hit.y==1. && p.z>1.06 && p.z<1.15){
        let dial=p.xy-vec2<f32>(0.,3.45);
        let index=atan2(dial.y,dial.x)*9.5492966;
        let spokes=abs(fract(index+.5)-.5);
        let major=abs(fract(index/5.+.5)-.5);
        let end=mix(2.985,3.12,1.-smoothstep(.02,.08,major));
        let ink=(1.-smoothstep(.016,.055,spokes))*smoothstep(2.89,2.91,length(dial))*(1.-smoothstep(end,end+.02,length(dial)));
        albedo=mix(albedo,vec3<f32>(.145,.041,.015),ink);
    }
    if(brass){albedo=vec3<f32>(.94,.51,.098);}
    let h=normalize(sun-d);
    let facing=max(0.,dot(n,sun));
    var vis=0.;
    if(facing>0.) { vis=merShadow(p+n*.009,sun,t); }
    let ao=clamp(.22+.35*merStone(p+n*.23,t).x/.23+.43*merStone(p+n*.77,t).x/.77,.2,1.);
    let ambient=mix(vec3<f32>(.17,.047,.022),vec3<f32>(.092,.116,.185),n.y*.5+.5);
    let key=vec3<f32>(4.0,3.19,2.42);
    let bounce=vec3<f32>(.12,.044,.021)*max(0.,-sun.x*n.x);
    var c=albedo*((ambient+bounce)*ao + key*facing*vis);
    if(sculpture || brass) {
        let r=reflect(d,n);
        var env=vec2<f32>(24.,0.);
        if (sculpture) { env=merCast(p+n*.009,r,t,24.); }
        var reflected=merSky(r,sun);
        if(brass) {reflected=mix(vec3<f32>(.42,.29,.13),vec3<f32>(2.3,1.4,1.),smoothstep(-.4,.4,r.y));}
        if(env.y>0.) {
            let other=p+n*.009+r*env.x;
            let on=merNormal(other,t);
            let shade=max(0.,dot(on,sun))*merShadow(other+on*.01,sun,t);
            reflected=vec3<f32>(.69,.33,.17)*(.048+key*shade);
        }
        let f=pow(1.-clamp(dot(-d,n),0.,1.),4.);
        c+=reflected*select(.032+.32*f,.86,brass)*select(vec3<f32>(1.),albedo,brass);
        c+=key*vis*pow(max(0.,dot(n,h)),310.)*2.7;
        c+=vec3<f32>(.10,.004,.001)*pow(max(0.,-n.y),2.)*ao;
        if(sculpture) {c+=vec3<f32>(.17,.002,.001)*pow(max(0.,dot(n,sun)),1.5);}
    }
    return c;
}

@fragment
fn fs_main(i:VertexOutput) -> FragmentOutput {
    let phase=u_material.phase;
    let lens=u_material.lens;
    let t=phase.x;
    let screen=vec2<f32>(i.world_position.x*phase.z,i.world_position.y);
    let eye=vec3<f32>(-2.45+sin(t)*1.72+lens.x*4.1,1.74+.27*cos(t)+lens.y*1.35,-9.3-.65*cos(t));
    let targetPoint=vec3<f32>(-.28,2.6,-.28);
    let forward=normalize(targetPoint-eye);
    let right=normalize(cross(vec3<f32>(0.,1.,0.),forward));
    let up=cross(forward,right);
    let ray=normalize(forward+(right*screen.x+up*screen.y)*.42/(phase.w*min(1.,phase.z)));
    let angle=.1+phase.y*1.45+.22*sin(t);
    let sun=normalize(vec3<f32>(-.82,sin(angle),-cos(angle)));
    let planeDepth=select(42.,-eye.y/min(ray.y,-.0001),ray.y<0.);
    let hit=merCast(eye,ray,t,min(planeDepth,42.));
    var c=merShade(eye,ray,sun,t,hit);
    if(hit.y==0. && planeDepth<42.) {
        let p=eye+planeDepth*ray;
        let rough=vec2<f32>(merNoise(p.xz*5.+cos(t)),merNoise(p.xz*vec2<f32>(4.,16.)+sin(t)))-.5;
        let n=normalize(vec3<f32>(rough.x*.012,1.,rough.y*.022));
        let r=reflect(ray,n);
        let reflected=merShade(p,r,sun,t,merCast(p,r,t,36.));
        let fresnel=.21+.62*pow(clamp(1.-dot(-ray,n),0.,1.),4.);
        c=mix(vec3<f32>(.001,.037,.047),reflected*vec3<f32>(.72,.91,.97),fresnel);
    }
    c = pow(max(c, vec3<f32>(0.)), vec3<f32>(1.13));
    c*=1.-.34*smoothstep(.45,1.53,length(i.world_position.xy));
    return pack_fragment_output(vec4<f32>(c,1.));
}
