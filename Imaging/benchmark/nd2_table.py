import nd2, glob, os, csv, datetime as dt, re
ROOT="/data/eth_images/raw/Guido Putignano Master's Thesis Data"
rows=[]
for p in sorted(glob.glob(ROOT+'/**/*.nd2', recursive=True)):
    rel=os.path.relpath(p, ROOT); folder=rel.split(os.sep)[0]; name=os.path.basename(p)
    with nd2.ND2File(p) as f:
        s=dict(f.sizes); fm=f.frame_metadata(0).channels[0]
        pos=fm.position.stagePositionUm
        jd=fm.time.absoluteJulianDayNumber
        t=(dt.datetime(1970,1,1)+dt.timedelta(seconds=round((jd-2440587.5)*86400))).isoformat() if jd else ''
        chans=f.metadata.channels
        desc=(f.text_info or {}).get('description','') if isinstance(f.text_info, dict) else str(f.text_info)
        mods=sorted(set(re.findall(r'Modality: ([^\r\n]+)', desc)))
        exps=re.findall(r'Exposure: ([^\r\n]+)', desc)
        v=f.voxel_size()
        parts=name[:-4].split('_')
        mag='40x' if '_40x_' in name else '20x'
        surf=[q for q in parts if re.match(r'(?i)(flat|topo|trans)',q)]
        rows.append(dict(folder=folder,file=name,pressure=parts[0],series=parts[1],date=parts[2],magnification=mag,
            surface=surf[0] if surf else '', n_z=s.get('Z',1), n_c=s.get('C',1), height=s['Y'], width=s['X'],
            channels='|'.join(c.channel.name for c in chans), modality='|'.join(mods),
            objective=chans[0].microscope.objectiveName, recorded_zoom=chans[0].microscope.zoomMagnification,
            recorded_px_um=round(v.x,4), z_step_um=round(v.z,3) if s.get('Z',1)>1 else '',
            stage_x_um=round(pos.x,1), stage_y_um=round(pos.y,1), acquired_utc=t, exposures='|'.join(exps)))
w=csv.DictWriter(open('/data/eth_images/work/nd2_inventory.csv','w'), fieldnames=list(rows[0]))
w.writeheader(); w.writerows(rows)
print(len(rows))
