// Umbra. Analytic eclipse, wave normals and an atmosphere in linear HDR.
// The native camera and the WebGPU view use the same world-space ray.
@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4<f32>(in.position.xy, 0.5, 1.0);
    out.world_position = vec3<f32>(in.position.xy, 0.0);
    return out;
}

fn umHash(v: vec2<f32>) -> f32 {
    var p = fract(v.xyx * vec3<f32>(0.1031,0.1030,0.0973));
    p += dot(p, p.yzx + vec3<f32>(33.33));
    return fract((p.x + p.y)*p.z);
}

fn umNoise(p:vec2<f32>) -> f32 {
    let cell=floor(p);
    var s=fract(p);
    s=s*s*(3.0 - 2.0*s);
    let a=mix(umHash(cell),umHash(cell+vec2<f32>(1.,0.)),s.x);
    let b=mix(umHash(cell+vec2<f32>(0.,1.)),umHash(cell+1.),s.x);
    return mix(a,b,s.y);
}

fn umFbm(p:vec2<f32>) -> f32 {
    var q=p;
    var v=0.;
    var amp=0.51;
    for(var i=0;i<6;i++) {
        v+=umNoise(q)*amp;
        q=vec2<f32>(q.x*1.67-q.y*1.23,q.y*1.67+q.x*1.23)+13.7;
        amp*=0.5;
    }
    return v;
}

fn umStars(q:vec2<f32>, density:f32, size:f32, phase:f32) -> vec3<f32> {
    let p=q*density;
    let seed=floor(p);
    let sparkle=umHash(seed+7.1);
    let center=vec2<f32>(umHash(seed-10.2),umHash(seed+21.16));
    let d=(fract(p)-center*0.72-0.14) / (size*density);
    let energy = 0.17 + 0.83*pow(sparkle,18.);
    let gleam=0.8+0.2*cos(phase*2.+sparkle*650.);
    let radius = 0.4+0.68*energy;
    let spot = exp(-dot(d,d)/(radius*radius));
    let glint = exp(-length(d)*0.5)*0.065 + 0.13*exp(-min(abs(d.x),abs(d.y))*4.-length(d)*0.27);
    return mix(vec3<f32>(0.46,0.76,1.),vec3<f32>(1.,0.67,0.37),center.x) * (spot+glint*energy*energy)*gleam*energy;
}

fn umSky(ray:vec3<f32>,t:f32,amount:f32,spread:f32) -> vec3<f32>{
    let mirror = spread > 0.;
    let dir=ray.xy/max(ray.z,0.01);
    let blue=vec3<f32>(0.018,0.117,0.21);
    let gold=vec3<f32>(1.,0.39,0.08);
    let mov=vec2<f32>(cos(t),sin(t));
    let haze=exp(-max(dir.y,0.)*6.5);
    let axis=vec2<f32>(dir.x+0.27*dir.y,dir.y-0.28*dir.x);
    let w=umFbm(axis*vec2<f32>(3.,6.)+mov*0.03);
    let cloud=umFbm(axis*vec2<f32>(5.,10.)+vec2<f32>(w*2.,w*2.5)+mov*0.032);
    let belt=exp(-abs(axis.y-0.31+w*0.14)*6.);
    let dust=pow(clamp(1.43*cloud-0.29,0.,1.),3.)*belt;
    var sky=vec3<f32>(0.001,0.0028,0.009)+blue*(haze*0.7+0.024 + dust*1.6);
    sky+=vec3<f32>(0.10,0.33,0.44)*dust*dust*2.8;
    sky+=vec3<f32>(0.095,0.225,0.34)*pow(haze,4.)*(1.2+w);
    if(!mirror) {
        let stars=umStars(dir,53.,0.00072,t)*2.4+umStars(dir+36.3,180.,0.00048,t)*0.45;
        sky+=stars*smoothstep(0.038,0.19,dir.y)*(0.33+dust*1.85);
    }

    // Project a distant sun and a nearer dark body onto the same tangent plane.
    let up=normalize(vec3<f32>(0.,1.,-0.247));
    let toward=normalize(vec3<f32>(0.,0.247,1.));
    let disk=vec2<f32>(ray.x,dot(ray,up))/max(0.1,dot(ray,toward));
    let r=length(disk);
    let angularRadius=0.151;
    let p=disk/angularRadius;
    let phi=atan2(p.y,p.x);
    let gap=(r-angularRadius)/angularRadius;
    let f=vec2<f32>(cos(phi),sin(phi));
    var stream = 0.49;
    var flame = 0.5;
    if (!mirror) {
        stream=umFbm(f*(9.+2.*gap)+mov*.35);
        flame=umFbm(f*54.+gap*vec2<f32>(2.,7.)+mov*1.1);
    }
    let raylen=0.105+0.6*stream*stream;
    let corona=exp(-max(gap,0.)/raylen)*(0.22+stream*stream*0.79+flame*flame*.7);
    let sunHalo=vec3<f32>(1.,0.305,0.069)*(corona*1.7 + 0.23*exp(-max(gap,0.)*1.22));
    sky+=sunHalo+vec3<f32>(1.,0.35,0.045)*exp(-abs(gap)*18.)*(flame+0.24)*3.4;
    let angle=0.54 + 0.20*sin(t);
    let slide=vec2<f32>(cos(angle),-sin(angle));
    let moon=p+slide*amount*0.64;
    let rm=length(moon);

    let edge = 0.98;
    let sphereZ=sqrt(max(0.,edge*edge-dot(moon,moon)));
    let relief=umFbm(moon*6.8+vec2<f32>(sphereZ*3.,0.7*sphereZ));
    let rim=pow(1.-min(1.,sphereZ),5.);
    let body=vec3<f32>(0.0015,0.003,0.006)*(0.25+relief*relief*1.8)
        + (vec3<f32>(0.03,0.072,0.114)+gold*0.18*max(0.,dot(f,slide)))*rim*(0.3+relief);
    // Filter the two silhouettes together to preserve a thin annulus.
    let sunWidth = max(.0055, spread/angularRadius);
    let moonWidth = max(.003, spread/angularRadius);
    let sunCoverage = 1.-smoothstep(1.-sunWidth,1.+sunWidth,length(p));
    let moonCoverage = 1.-smoothstep(edge-moonWidth,edge+moonWidth,rm);
    sky=mix(sky,body,moonCoverage);
    let visibleSun=max(0.,sunCoverage-moonCoverage);
    sky+=vec3<f32>(9.,5.35,1.95)*visibleSun*(0.54+0.65*flame);
    let bead=length(p-slide);
    let flare=exp(-bead*5.)+0.016*exp(-bead*1.8);
    sky+=vec3<f32>(1.,0.55,0.21)*(flare*(.65+amount)+2.1*exp(-bead*12.)+
        select(0.27,0.,mirror)*exp(-abs(p.y-slide.y)*270.-abs(p.x-slide.x)*2.));
    let horizon=exp(-max(dir.y,0.)*34.);
    sky+=vec3<f32>(1.,0.375,0.098)*horizon*(.5+1.9*amount)*exp(-abs(dir.x)*4.3);
    return sky;
}

fn umCliffs(x:f32, layer:f32) -> f32 {
    let q=vec2<f32>(x*5.5+7.*layer,layer*47.12+3.);
    let hills=umFbm(q);
    let crags=abs(umFbm(q*2.65)-.49);
    let basin=smoothstep(.05,.67,abs(x+.05*layer));
    return 0.004+(.024+basin*.21)*(hills+crags*.58);
}

fn umCoast(d:vec3<f32>,sky:vec3<f32>,shift:f32,blur:f32) -> vec3<f32> {
    let p=d.xy/d.z;
    var result=sky;
    for (var i=0; i<3; i++) {
        let k=f32(i);
        let x=p.x+shift*0.004*(k+1.);
        let h=umCliffs(x,k)*(1.4-0.34*k)-k*0.009;
        let fog=(1.1-k*.48);
        let slope=umFbm(vec2<f32>(x*35.-p.y*sign(x)*19.,p.y*10.+k*43.));
        let light=0.35+0.64*smoothstep(.0,.13,h-p.y)+0.65*slope*slope;
        let rock=(vec3<f32>(.021,.055,.08)*fog + vec3<f32>(.32,.087,.017)*exp(-abs(x)*6.)*fog)*light;
        result=mix(result,rock,1.-smoothstep(h-blur,h+blur,p.y));
    }
    return result;
}

// Project the one-pixel footprint onto the water plane. Each wave sees a
// different bandwidth, especially at grazing angles near the horizon.
struct UmSurface {
    normal: vec3<f32>,
    spread: f32,
}

// Analytic derivatives of a simplex field. Compact kernels overlap without
// seams. The peak slope stays finite even at the cell vertices.
fn umCornerSlope(delta: vec2<f32>, cell: vec2<f32>) -> vec2<f32> {
    let m = max(0., .5 - dot(delta,delta));
    let angle = 6.2831853 * umHash(cell);
    let g = vec2<f32>(cos(angle), sin(angle));
    let m3 = m*m*m;
    return 13.5*m3 * (m*g - 8.*delta*dot(g,delta));
}

fn umSlope(p: vec2<f32>) -> vec2<f32> {
    let cell = floor(p + dot(p, vec2<f32>(.3660254)));
    let d = p - (cell - dot(cell, vec2<f32>(.2113248654)));
    let stepDir = select(vec2<f32>(0.,1.), vec2<f32>(1.,0.), d.x > d.y);
    return umCornerSlope(d,cell)
         + umCornerSlope(d-stepDir+.2113248654,cell+stepDir)
         + umCornerSlope(d-.57735027,cell+1.);
}

fn umWater(q0: vec2<f32>, t: f32, px: vec2<f32>, py: vec2<f32>) -> UmSurface {
    // Longer crests along the wind. A broad underlying swell bends the
    // shorter waves, without the crossed stripes of summed plane waves.
    let orbit = vec2<f32>(cos(t),sin(t));
    let swellWeight = exp(-.43 * (dot(px,px) + dot(py,py)));
    let swell = swellWeight * umSlope(q0 * .157 + orbit*.5);
    let q = q0 + .28 * swell;
    var slope = vec2<f32>(.011,.021)*swell;
    var variance = .00038 * (1.-swellWeight*swellWeight);
    var amp = .042;
    var scale = .335;
    var across = vec2<f32>(.977,.213);
    for (var j=0; j<6; j++) {
        let along = vec2<f32>(-across.y,across.x);
        let stretch = .54 + .11 * sin(f32(j)*4.71);
        let dx = scale*vec2<f32>(dot(px,across)*stretch, dot(px,along));
        let dy = scale*vec2<f32>(dot(py,across)*stretch, dot(py,along));
        let gain = exp(-21.*(dot(dx,dx)+dot(dy,dy)));
        let flow = vec2<f32>(cos(t+f32(j)*2.1),sin(t+f32(j)*2.1));
        let uv = scale * vec2<f32>(dot(q,across)*stretch, dot(q,along));
        let g = umSlope(uv + flow * (.58 + .49 * sqrt(scale)) + f32(j)*15.27);
        slope += (g.x*across*stretch + g.y*along) * (amp * gain);
        variance += amp*amp*(1.-gain*gain);
        let a = .31*sin(f32(j)*3.61+1.83);
        across = vec2<f32>(cos(a),sin(a));
        scale *= 1.93;
        amp *= .744;
    }
    let n = normalize(vec3<f32>(slope.x,1.,slope.y*.79));
    return UmSurface(n, sqrt(.000081 + variance * .32));
}

@fragment
fn fs_main(i: VertexOutput) -> FragmentOutput {
    let t=u_material.phase.x;
    let amount=u_material.phase.y;
    let aspect=u_material.phase.z;
    let lens=u_material.lens;
    let screen=vec2<f32>(i.world_position.x*aspect,i.world_position.y);
    let focus=0.46/(u_material.phase.w*min(1.,aspect*1.5));
    let dir=normalize(vec3<f32>(screen*focus+vec2<f32>(lens.x*.45,lens.y*.24+.154),1.));
    let eye=vec3<f32>(sin(t)*.24+lens.x*3.,1.12+.08*cos(t),.56*cos(t)+lens.y*5.);
    var color=vec3<f32>(0.);
    if(dir.y>=0.){
        color=umCoast(dir,umSky(dir,t,amount,0.),eye.x,.0006);
    } else {
        let view = dir.xy / dir.z;
        let pixel = 2. * focus / lens.w;
        let dip = max(-view.y, pixel);
        let ground = vec2<f32>(view.x,1.);
        let extent = 3. * eye.y / dip;
        let dx = vec2<f32>(pixel * extent,0.);
        let dy = ground * (pixel * extent / dip);
        let surface = umWater(eye.xz*3. + ground*extent,t,dx,dy);
        let n = surface.normal;
        let bounce=reflect(dir,n);
        let mirrorRay=normalize(vec3<f32>(bounce.x,max(0.0002,bounce.y),max(.05,bounce.z)));
        let reflection=umCoast(mirrorRay,umSky(mirrorRay,t,amount,surface.spread),eye.x,surface.spread*.58);
        let fres=0.027+0.973*pow(1.-clamp(dot(-dir,n),0.,1.),5.);
        let depth=vec3<f32>(.001,.009,.014)*(0.45+0.55*n.y);
        color=mix(depth,reflection*vec3<f32>(.89,.94,1.),fres);
        color+=vec3<f32>(0.003,0.008,.012)*exp(58.*dir.y);
    }
    let vignette=1.-0.27*smoothstep(0.2,1.6,length(i.world_position.xy));
    return pack_fragment_output(vec4<f32>(color*vignette,1.));
}
