from pathlib import Path
import argparse, csv, json
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('series', nargs='+', type=Path)
args = parser.parse_args()
# Fixed flat-interior masks, chosen in the actual Cornell 1080p view before
# comparing candidates. Exclude object and hard-shadow silhouette boundaries.
regions = {
    'tall_box_shadow': (1060, 400, 1230, 850),
    'green_wall_shadow': (1480, 600, 1570, 820),
    'floor_shadow': (1280, 945, 1400, 1035),
    'short_box_front': (730, 600, 910, 830),
    'green_wall_lit_control': (1460, 180, 1590, 320),
}

def hp11(a):
    center = a[:,5:-5,5:-5]
    mean = sum(a[:, y:y+center.shape[1], x:x+center.shape[2]]
               for y in range(11) for x in range(11)) / 121
    return center - mean

for directory in args.series:
    frames = list(csv.DictReader((directory/'frames.csv').open()))
    if len(frames) < 2:
        raise ValueError(f'{directory}: temporal diagnostics require at least two captured frames')
    roi_frames = {name: [] for name in regions}
    for f in frames:
        with Image.open(directory/f"frame-{int(f['capture_index']):04}.png") as im:
            rgb = np.asarray(im.convert('RGB'), dtype=np.float32)
            height,width,_ = rgb.shape
        for name, roi in regions.items():
            x0,y0,x1,y1 = [round(v*(width/1920 if i%2==0 else height/1080)) for i,v in enumerate(roi)]
            if x1-x0 <= 10 or y1-y0 <= 10:
                raise ValueError(f'{directory}: resolution is too small for the 11x11 {name} diagnostic')
            roi_frames[name].append(rgb[y0:y1,x0:x1] @ np.array([.2126,.7152,.0722], dtype=np.float32))
    output = {'series':str(directory), 'frame_count':len(frames), 'first_frame':frames[0],
        'last_frame':frames[-1], 'domain':'display-referred RGB luminance, byte scale 0..255; not HDR energy',
        'spatial_metric':'RMS residual to 11x11 box mean; includes real spatial detail, not a ground-truth error',
        'temporal_metric':'RMS around each pixel temporal mean; pure stability proxy only with frozen light/camera',
        'regions':{}}
    for name,values in roi_frames.items():
        a=np.stack(values); hp=hp11(a); mean=float(a[:,5:-5,5:-5].mean())
        spatial=float(np.sqrt(np.mean(hp**2)))
        temporal=float(np.sqrt(np.mean((a-a.mean(axis=0,keepdims=True))**2)))
        delta=float(np.sqrt(np.mean(np.diff(a,axis=0)**2)))
        output['regions'][name]={
            'roi_at_1080p':regions[name], 'mean_luma':mean,
            'spatial_hp11_rms':spatial,'spatial_hp11_rms_over_mean':spatial/max(mean,1e-6),
            'temporal_std_rms':temporal,'temporal_std_rms_over_mean':temporal/max(mean,1e-6),
            'frame_difference_rms':delta,'frame_difference_rms_over_mean':delta/max(mean,1e-6),
            'temporal_mean_hp11_rms':float(np.sqrt(np.mean(hp.mean(axis=0)**2))),
            'per_pixel_temporal_std_p95':float(np.percentile(a.std(axis=0),95)),
        }
    directory.with_suffix('.noise.json').write_text(json.dumps(output,indent=2))
    print(directory.name)
    for name,row in output['regions'].items():
        print(name,'mean',round(row['mean_luma'],4),'spatial',round(row['spatial_hp11_rms'],4),
              'temporal',round(row['temporal_std_rms'],4),'delta',round(row['frame_difference_rms'],4))
