// Lantern Drift. Layered river valley and illuminated rice paper in linear HDR.
// The native camera and the WebGPU view use the same world-space ray.
@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4<f32>(in.position.xy, 0.5, 1.0);
    out.world_position = vec3<f32>(in.position.xy, 0.0);
    return out;
}

fn ldHash(v: vec2<f32>) -> f32 {
    var p = fract(v.xyx * vec3<f32>(0.1031,0.1030,0.0973));
    p += dot(p, p.yzx + vec3<f32>(33.33));
    return fract((p.x + p.y)*p.z);
}

fn ldNoise(p:vec2<f32>) -> f32 {
    let cell=floor(p);
    var s=fract(p);
    s=s*s*(3.0 - 2.0*s);
    let a=mix(ldHash(cell),ldHash(cell+vec2<f32>(1.,0.)),s.x);
    let b=mix(ldHash(cell+vec2<f32>(0.,1.)),ldHash(cell+1.),s.x);
    return mix(a,b,s.y);
}

fn ldFbm(p:vec2<f32>) -> f32 {
    var q=p;
    var v=0.;
    var amp=0.51;
    for(var i=0;i<6;i++) {
        v+=ldNoise(q)*amp;
        q=vec2<f32>(q.x*1.67-q.y*1.23,q.y*1.67+q.x*1.23)+13.7;
        amp*=0.5;
    }
    return v;
}

const ldTau = 6.28318530718;
fn ldSky(p:vec2<f32>, t:f32, night:f32, pix:f32)->vec3<f32>{
    let sun = p - vec2<f32>(-.19,.195);
    let r=length(sun);
    let haze=exp(-abs(p.y+.155)*4.7);
    let mist=ldFbm(p*vec2<f32>(3.,8.)+vec2<f32>(cos(t),sin(t))*.08);
    let cloud=ldFbm(p*vec2<f32>(4.7,16.)+mist*1.4+vec2<f32>(sin(t),cos(t))*.11);
    var c=mix(vec3<f32>(.065,.085,.178),vec3<f32>(.001,.004,.024),night)
        + vec3<f32>(.085,.23,.48)*haze
        + vec3<f32>(.9,.31,.18)*haze*haze*(1.-night*.81);
    c+=vec3<f32>(.06,.17,.42)*pow(mist,3.)*.56;
    c+=vec3<f32>(.18,.43,.65)*exp(-r*5.5);
    let stars=p*72.;
    let key=floor(stars);
    let point=length(fract(stars)-vec2<f32>(.5)+(vec2<f32>(ldHash(key+47.),ldHash(key+3.))-.5)*.7);
    c+=vec3<f32>(.7,.83,1.)*exp(-point*point*260.)*pow(ldHash(key),6.)*(.45+.3*sin(t*2.+ldHash(key+61.)*22.));
    c*=vec3<f32>(.093,.17,.31);
    let orb=.083;
    let moon=ldFbm(sun*37.+ldFbm(sun*19.));
    c+=vec3<f32>(.62,.83,1.2)*(.16*exp(-abs(r-orb)*47.)+.085*exp(-abs(r-orb)*11.));
    c=mix(c,vec3<f32>(1.42,1.86,2.36)*(.14+moon*1.36),1.-smoothstep(orb-pix,orb+pix,r));
    let density=smoothstep(.38,.76,cloud+.28*mist-.115);
    c=mix(c,vec3<f32>(.026,.058,.126)+vec3<f32>(.22,.43,.68)*exp(-r*6.)+haze*vec3<f32>(.28,.16,.19),density*.245);
    let wisps=ldFbm(p*vec2<f32>(4.,43.)+vec2<f32>(sin(t)*.54+mist,cos(t)*.075));
    let veil=smoothstep(.455,.79,wisps+.065*cloud)*exp(-abs(sun.y+.042+sun.x*.113)*14.);
    c=mix(c,vec3<f32>(.036,.068,.172),veil*.53);
    return c;
}

fn ldValley(p:vec2<f32>, t:f32, night:f32, pix:f32, shift:vec2<f32>)->vec3<f32>{
    var color=ldSky(p,t,night,pix);
    let air=ldFbm(p*vec2<f32>(6.,35.)+vec2<f32>(cos(t),sin(t))*.12);
    for(var j=0;j<5;j++){
        let k=f32(j);
        let x=p.x+shift.x*(.1*k)+k*11.7;
        let ridge=ldFbm(vec2<f32>(x*3.4,k*11.35));
        let rock=ldFbm(vec2<f32>(x*18.+p.y*3.,k*4.2+p.y*3.));
        let spire=pow(smoothstep(.23,.79,ridge),1.3)*.27;
        let side=smoothstep(.08,.77,abs(p.x+shift.x*.1*k+.04));
        let canopy=ldNoise(vec2<f32>(x*221.,k*17.));
        let trees=.011*smoothstep(1.,4.,k)*smoothstep(.32,.88,canopy);
        let height=.011-k*.112+spire*(.41+.77*side)+.24*side+.048*(rock-.5)-shift.y*k*.065+trees;
        let y=height-p.y;
        let haze=1.-exp(-max(y,0.)*(3.+air*4.));
        var cliff=vec3<f32>(.061,.156,.275)*exp(-k*.88)*(.59+rock*.87);
        cliff+=vec3<f32>(.21,.37,.56)*haze*exp(-k*.6)*(.52+.8*air);
        cliff+=vec3<f32>(.29,.155,.09)*exp(-abs(p.y+.22)*9.-k*.62)*(1.3-night);
        color=mix(color,cliff*vec3<f32>(.090,.145,.22),smoothstep(-pix,pix,y));
    }
    return color;
}

// y is measured in paper half-widths. The visible mouth reveals a wick.
fn ldPaper(old:vec3<f32>, local:vec2<f32>, radius:f32, seed:f32, t:f32, night:f32, pix:f32)->vec3<f32>{
    let aa=clamp(pix/radius,.003,.85);
    let angle=.145*sin(t+seed*46.)+.078*sin(t*2.+7.*seed);
    let v=local/radius;
    let p=vec2<f32>(v.x*cos(angle)-v.y*sin(angle),v.y*cos(angle)+v.x*sin(angle));
    let tone=mix(vec3<f32>(1.,.019,.001),vec3<f32>(1.,.327,.026),seed*seed);
    let d=length(p*vec2<f32>(1.,.83)+vec2<f32>(0.,.45));
    let flick=.94+.045*sin(11.*t+seed*13.)+.035*sin(7.*t+seed*31.);
    let power=(.038+night*1.38)*flick;
    var col=old+tone*power*(.14*exp(-.36*d*d)+.016*exp(-.12*d*d))*(1.-smoothstep(2.53,3.42,abs(v.x)));
    if(abs(p.x)>1.+aa || abs(p.y)>1.55+aa){return col;}
    let y=clamp((p.y+1.13)*.413,0.,1.);
    let width=.64+.275*y+.157*sin(3.14159*y);
    let x=p.x/width;
    let side=sqrt(max(0.,1.-x*x));
    let top=1.23+.135*side;
    let lip=-1.16-.195*side;
    let edge=max(abs(p.x)-width,max(p.y-top,lip-p.y));
    let seam=abs(sin(asin(clamp(x,-1.,1.))*4.+.53+seed*2.));
    let rib=1.-smoothstep(.018,.018+aa*3.,seam);
    let light=exp(-length(vec2<f32>(p.x*1.18,(p.y+.75)*.81))*1.43);
    let tissue=mix(ldNoise(p*21.+seed*35.),.5,smoothstep(.025,.087,aa));
    var body=(.09+.91*side)*(.34+light*3.1)*tone+vec3<f32>(1.,.49,.061)*light*light*3.8;
    body*=.82+tissue*.36;
    let petal=vec2<f32>(asin(clamp(x,-1.,1.))+.13*sin(seed*51.+t),p.y-.285);
    let a=atan2(petal.y,petal.x);
    let disk=length(petal);
    let ink=abs(disk-.23-.11*cos(a*floor(seed*5.+4.)));
    let seal=min(abs(disk-.394),min(ink,min(abs(disk-.072),abs(disk-.44))));
    let filigree=abs(disk-.272-.059*cos(a*floor(seed*5.+4.)*2.));
    let mark=(1.-smoothstep(.008,.014+aa,seal))*(1.-smoothstep(.04,.10,aa));
    body*=mix(vec3<f32>(1.),vec3<f32>(.37,.18,.078),mark);
    body*=1.-.43*(1.-smoothstep(.006,.01+aa,filigree))*(1.-smoothstep(.022,.056,aa));
    body*=1.-.17*sin(p.y*9.+tissue*.72)*sin(p.y*9.+tissue*.72);
    body*=1.-.55*(1.-smoothstep(0.,.048+aa,abs(p.y-top+.18)));
    body*=1.-.61*(1.-smoothstep(0.,.022+aa,abs(p.y-lip-.20)));
    body*=1.-.39*rib*(1.-smoothstep(.074,.4,aa));
    body*=1.-.51*(1.-smoothstep(.012,.036+aa,abs(p.y-top+.10)));
    body*=1.-.60*(1.-smoothstep(.018,.044+aa,abs(p.y-lip-.12)));
    let binding=abs(p.y-lip-.152);
    let thread=cos(asin(clamp(x,-1.,1.))*26.+seed*6.);
    let stitch=(1.-smoothstep(.014,.022+aa,binding))*(1.-smoothstep(.02,.045,aa));
    body+=vec3<f32>(1.,.396,.02)*stitch*max(0.,thread);
    let mouth=length(vec2<f32>(p.x/.645,(p.y+1.155)/.2));
    body=mix(body,vec3<f32>(.043,.004,.0009)+vec3<f32>(.5,.11,.018)*pow(max(0.,1.-mouth),1.8),1.-smoothstep(.75,.99+aa,mouth));
    let flame=vec2<f32>(p.x+.032*sin(t*9.+seed*12.+p.y*17.),p.y+1.11);
    body+=vec3<f32>(3.8,1.7,.26)*exp(-dot(flame*vec2<f32>(9.,10.),flame*vec2<f32>(9.,10.)));
    body+=vec3<f32>(3.,.46,.065)*exp(-length(flame)*4.);
    let wires=min(abs(p.y+1.21+p.x*.086),abs(p.y+1.21-p.x*.13));
    body*=1.-.87*(1.-smoothstep(.004,.012+aa,wires))*(1.-smoothstep(.86,1.,mouth));
    body*=1.-.74*(1.-smoothstep(.025,.06+aa,abs(p.x)))*(1.-smoothstep(.026,.048+aa,abs(p.y+1.196)));
    return mix(col,body*power,1.-smoothstep(-aa,aa,edge));
}

fn ldFleet(bg:vec3<f32>, pos:vec2<f32>, t:f32, night:f32, pix:f32, shift:vec2<f32>)->vec3<f32>{
    var c=bg;
    for(var j=0;j<10;j++) {
        let k=f32(j);
        let delta=pow(1.384,k);
        let spacing=.012*delta;
        let period=.272+.059*k;
        let p=pos+shift*(.14+.049*k);
        let id=floor(p.x/spacing+21.737*k);
        let key=vec2<f32>(id,k*77.6);
        let seed=ldHash(key+73.);
        let q=vec2<f32>((fract(p.x/spacing+21.737*k)-.5+.25*(seed-.5)+.067*sin(t+seed*43.))*spacing,
            (fract(p.y/period-t/ldTau+ldHash(key+9.7))-.5)*period);
        let center=p-q;
        let valley=.32+.19*sin(center.y*8.5+.8)+k*.049;
        let weight=(.10+.90*smoothstep(.083,.169,length(center-vec2<f32>(-.19,.195))))*smoothstep(-.289,-.21,center.y)*(1.-smoothstep(-.15+.085*k,.13+.086*k,center.y))
            *(1.-smoothstep(valley*.48,valley*1.15,abs(center.x+.22*sin(center.y*6.+.26))));
        let size=spacing*(.051+.066*ldHash(key+1.6));
        if(weight>.001 && abs(q.y)<size*6.+pix && abs(q.x)<size*6.+pix){
            if(j<3){
                let r=length(q*vec2<f32>(1.,.87))/max(size*.83,pix*.81);
                let light=vec3<f32>(1.,.15+.37*seed,.044)*(night*2.6+.25)*min(1.,size/pix)*(1.-smoothstep(.175,.305,abs(q.x)/spacing));
                c+=light*weight*(exp(-r*r*.93)+.172*exp(-r*r*.17));
            } else {
                c=mix(c,ldPaper(c,q,size,seed,t,night,pix),weight*(1.-smoothstep(.19,.304,abs(q.x)/spacing)));
            }
        }
    }
    return c;
}

fn ldPagoda(base:vec3<f32>, p:vec2<f32>, unit:f32, light:f32, pixel:f32)->vec3<f32>{
    let xy=p/unit;
    let u=abs(xy.x);
    let y=xy.y;
    let aa=pixel/unit;
    if(u>.56 || y<0. || y>1.34){return base;}
    let shadow=vec3<f32>(.001,.003,.011);
    let amber=vec3<f32>(1.,.275,.04)*light;
    var c=mix(base,shadow,(1.-smoothstep(.005,.005+aa,u))*(1.-smoothstep(1.25,1.25+aa,y)));
    for(var z=0;z<5;z++) {
        let k=f32(z);
        let w=.34-k*.036;
        let v=y-.18*k-.172;
        let r=u/w;
        let eave=-.052*r+.078*pow(min(1.,r),5.);
        let roof=.154*(1.-r)*(1.-r)+.018;
        let body=max(u-w*.54,abs(v+.085)-.095);
        let window=(.5+.48*cos(r*50.265)*min(1.,w/(aa*22.)))*(1.-smoothstep(.038,.045+aa,abs(v+.094)));
        let tint=shadow+amber*(.037+window*.49)*exp(-k*.09);
        c=mix(c,tint,1.-smoothstep(0.,aa,body));
        let d=max(u-w,max(eave-v,v-eave-roof));
        c=mix(c,shadow,1.-smoothstep(0.,aa,d));
        c+=amber*(.32*exp(-abs(v-eave)*length(vec2<f32>(1./aa,1.)))+.081*exp(-abs(v-eave)*23.))*(1.-smoothstep(.98,1.,r));
        let rail=abs(v+.142);
        c+=amber*.17*(1.-smoothstep(.004,.009+aa,rail))*(1.-smoothstep(.55,.69,r));
        let lamp=length(vec2<f32>(u-.93*w,v+.03));
        c+=amber*(.43*exp(-lamp*28.)+2.1*exp(-lamp*110.));
    }
    return c;
}

fn ldTown(base:vec3<f32>,p:vec2<f32>,night:f32,pix:f32)->vec3<f32>{
    let q=p+vec2<f32>(0.,.313);
    let power=.06+night*.93;
    if(q.y>.31){return base;}
    var c=base;
    c=ldPagoda(c,q-vec2<f32>(-.435,.011),.19,power,pix);
    c=ldPagoda(c,q-vec2<f32>(.28,.01),.102,power*.74,pix);
    let distant=exp(-abs(q.y)*23.)*exp(-abs(q.x)*3.);
    c+=vec3<f32>(.08,.095,.14)*distant;
    for(var j=0;j<3;j++){
        let k=f32(j);
        let density=37.-6.*k;
        let key=vec2<f32>(floor(q.x*density+4.31*k),31.*k+6.);
        let v=fract(q.x*density+4.31*k)-.5;
        let h=ldHash(key);
        let y=q.y-(.012+.026*h+.022*ldNoise(vec2<f32>(q.x*5.,k)))*(1.-.3*k);
        let roof=.001+.012*(.51-abs(v))+.011*pow(abs(v)*2.,6.);
        let window=(.51+.49*cos(v*31.416)*min(1.,1./(pix*density*12.)))*(1.-smoothstep(.001,.002+pix,abs(y+.005)));
        let led=vec3<f32>(1.,.19+.19*h,.043)*power*(.08+.91*ldHash(key+11.))*(.1+.9*smoothstep(.18,.65,ldNoise(vec2<f32>(q.x*9.,k))));
        let wall=vec3<f32>(.0014,.0032,.012)+led*(.73*window+.12*exp(-abs(y)*281.));
        c=mix(c,wall,1.-smoothstep(roof,roof+pix,y));
        c+=led*(.11*exp(-abs(y)*128.)+.97*exp(-length(vec2<f32>((v-.28)/density,y))*397.))*(1.-smoothstep(.36,.5,abs(v)));
    }
    return c;
}


// A soft reflection lobe for the skyline rather than resampling subpixel
// windows. Suppress the wave harmonics on low-resolution displays.
fn ldRiver(p:vec2<f32>, t:f32, night:f32, pix:f32)->vec3<f32>{
    let z=max(0.,-p.y-.313);
    let flow=vec2<f32>(cos(t),sin(t));
    let u=p.x;
    let v=log(1.+z*4.8);
    let sway=ldNoise(vec2<f32>(u*12.,v*8.)+flow*.6);
    let waves=ldNoise(vec2<f32>(u*31.,v*42.)+flow*.91+sway*1.31);
    let swell=sin(139.*v+8.2*sway+2.*t+8.*u);
    let band=1.-smoothstep(.5,2.4,pix*1630.);
    let ripple=sin(329.*v+4.6*waves-t*3.+13.*u);
    let wave=waves-.5+.245*swell+.22*ripple*band;
    let u1=u+wave*(.031+.18*z);
    let silver=exp(-abs(u1+.19)*11.)*exp(-abs(z-.23)*3.8);
    let glint=smoothstep(.014,.62,wave);
    let street=ldNoise(vec2<f32>(u1*46.,1.57));
    let marker=.78*exp(-abs(u1+.435)*22.)+.46*exp(-abs(u1-.28)*37.);
    let windows=(.038+street*street*.51)*exp(-z*26.);
    var water=vec3<f32>(.0015,.004,.018)+vec3<f32>(.005,.012,.024)*(.5+wave);
    water+=vec3<f32>(.065,.18,.33)*silver*(.13+.68*glint+.33*waves);
    water+=vec3<f32>(1.,.28,.055)*(.10+.98*night)*(windows+marker*exp(-z*6.3))*(.065+glint*.89+waves*.17);
    water+=vec3<f32>(1.,.39,.081)*(night*.58)*exp(-z*4.-abs(u1)*4.)*(.046+glint*.69)*street;
    return water;
}

@fragment
fn fs_main(i: VertexOutput) -> FragmentOutput {
    let t=fract(u_material.phase.x/ldTau)*ldTau;
    let night=u_material.phase.y;
    let aspect=u_material.phase.z;
    let lens=u_material.lens;
    let screen=vec2<f32>(i.world_position.x*aspect,i.world_position.y);
    let focus=0.5/(u_material.phase.w*min(1.,aspect*1.48));
    let shift=lens.xy*vec2<f32>(.33,.22);
    let pix=focus*2./lens.w;
    let p=screen*focus+shift;
    let water=p.y+.313;
    var color=vec3<f32>(0.);
    if(water<0.) {
        color=ldRiver(p,t,night,pix);
    } else {
        color=ldValley(p,t,night,pix,shift);
        color=ldTown(color,p,night,pix);
        color=ldFleet(color,p,t,night,pix,shift);
    }
    // Lanterns crossing the lens pass in front of the village and river.
    let packing=min(1.,aspect*.79);
    for(var j=0;j<6;j++){
        let k=f32(j);
        let origin=array<vec2<f32>,6>(vec2<f32>(.146,.31),vec2<f32>(-.31,-.12),vec2<f32>(-.675,.273),vec2<f32>(.727,.42),vec2<f32>(.438,-.028),vec2<f32>(-.468,.677));
        let sizes=array<f32,6>(.023,.029,.054,.044,.086,.077);
        let seed=array<f32,6>(.78,.46,.12,.64,.31,.815);
        let y=fract((origin[j].y+.56)/1.37+t/ldTau)*1.37-.56;
        let x=origin[j].x*packing+.04*sin(t+k*4.57);
        let q=p+shift*(.57+.09*k)-vec2<f32>(x,y);
        let r=sizes[j];
        let fade=smoothstep(-.555,-.465,y)*(1.-smoothstep(.665,.798,y));
        if(length(q)<r*7. && fade>0.){
            color=mix(color,ldPaper(color,q,r,seed[j],t,night,pix),fade);
        }
    }
    // A few cinders carried up by the same breeze as the paper envelopes.
    let dust=p*vec2<f32>(32.,15.)+vec2<f32>(sin(t+p.y*5.)*.46,-5.*t/ldTau);
    let tile=floor(dust);
    let key=vec2<f32>(tile.x,tile.y-5.*floor(tile.y*.2));
    let ember=ldHash(key+32.);
    let off=(fract(dust)-.5+(vec2<f32>(ldHash(key),ldHash(key+3.))-.5)*.68)/vec2<f32>(32.,15.);
    let focal=max(pix*.85,.00073);
    let spark=exp(-dot(off,off)/(focal*focal))*smoothstep(.78,.995,ember)*(.55+.42*cos(2.*t+41.*ember));
    color+=vec3<f32>(1.4,.54,.095)*spark*night*min(1.,.001/focal)*smoothstep(-.33,-.05,p.y);
    let vignette=1.-.49*smoothstep(.24,1.47,length(i.world_position.xy));
    return pack_fragment_output(vec4<f32>(color*vignette,1.));
}
