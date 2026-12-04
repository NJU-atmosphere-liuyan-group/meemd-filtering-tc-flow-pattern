"""Case checkpoints, caching, and global normalization pipeline."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import numpy as np

from .classification import classify_case, normalize_scores
from .data import GridSpec, genesis_records, load_track_at, read_case
from .decomposition import Config, decompose_field, reconstruct_scales, metadata
from .selection import ScaleSelection, select_background


def _json(path,value):
    target=Path(path)
    with target.open('x',encoding='utf-8') as handle:
        json.dump(value,handle,indent=2,ensure_ascii=False)


def run_case(tc_root,genesis_root,ibtracs,year,index,output,config=Config(),workers=1,additional=False,
             selection=ScaleSelection(),grid=GridSpec()):
    """Run one genesis entry. Existing completed fields are reused after signature check."""
    record=genesis_records(genesis_root,year,additional)[index-1]
    if record['index']!=index:raise ValueError('case index mismatch')
    suffix='_add' if additional else ''
    folder=Path(output)/str(year)/f'{index:03d}_{record["name"]}{suffix}'
    folder.mkdir(parents=True,exist_ok=True)
    fields,lon,lat=read_case(tc_root,record,grid)
    backgrounds={}
    details={}
    selection_details={}
    selection_json=json.dumps(asdict(selection),sort_keys=True)
    for name,field in fields.items():
        target=folder/f'{name}_filtered.npz'
        signature=hashlib.sha256(field.tobytes()+lon.tobytes()+lat.tobytes()+repr(config).encode()).hexdigest()
        if target.exists():
            with np.load(target) as saved:
                if str(saved['signature'])!=signature:raise ValueError(f'{target}: input or config changed')
                components=saved['components'].copy()
                details[name]=json.loads(str(saved['metadata_json']))
                old_selection=str(saved['selection_json']) if 'selection_json' in saved else None
                result=saved['result2'].copy() if old_selection!=selection_json else None
            background,chosen=select_background(components,selection,lon,lat)
            if old_selection!=selection_json:
                temporary=folder/f'{name}_filtered.partial.npz'
                with temporary.open('wb') as handle:
                    np.savez_compressed(handle,result2=result,components=components,background=background,
                                        lon=lon,lat=lat,signature=signature,metadata_json=json.dumps(details[name]),
                                        selection_json=selection_json)
                temporary.replace(target)
            backgrounds[name]=background
            selection_details[name]=chosen
            continue
        start=perf_counter()
        result,info=decompose_field(field,config,workers)
        components=reconstruct_scales(result)
        background,chosen=select_background(components,selection,lon,lat)
        info.update({'input_sha256':signature,'elapsed_seconds':perf_counter()-start})
        temporary=folder/f'{name}_filtered.partial.npz'
        with temporary.open('wb') as handle:
            np.savez_compressed(handle,result2=result,components=components,background=background,
                                lon=lon,lat=lat,signature=signature,metadata_json=json.dumps(info),
                                selection_json=selection_json)
        temporary.replace(target)
        backgrounds[name]=background;details[name]=info;selection_details[name]=chosen
    track=load_track_at(ibtracs,record['time'])
    classified=classify_case(backgrounds['u'].T,backgrounds['v'].T,backgrounds['slp'].T,
                             lon,lat,record['lon'],record['lat'],track)
    output_record={**record,'year':year,'source':'additional' if additional else 'main',
                   'time':record['time'].isoformat(),**classified,
                   'track_candidates':len(track),'decomposition':details,
                   'selection_config':asdict(selection),
                   'scale_selection':selection_details,
                   'grid':asdict(grid),
                   'sampling':'850 hPa u/v and SLP mean(-72h,-66h); PTC track at -69h'}
    score_file=folder/'scores.json'
    if score_file.exists():
        old=json.loads(score_file.read_text(encoding='utf-8'))
        if (old.get('scale_selection')==selection_details and old['scores']!=output_record['scores']):
            raise ValueError('saved score differs from recomputation')
        temporary=folder/'scores.partial.json'
        temporary.write_text(json.dumps(output_record,indent=2,ensure_ascii=False),encoding='utf-8')
        temporary.replace(score_file)
    else:_json(score_file,output_record)
    return output_record


def aggregate(output,season_only=False):
    files=sorted(Path(output).glob('*/*/scores.json'))
    if not files:raise ValueError('no classification records')
    records=[json.loads(p.read_text(encoding='utf-8')) for p in files]
    if season_only:records=[r for r in records if 6<=int(r['time'][5:7])<=10]
    configurations={json.dumps({'decomposition':{k:info.get(k) for k in ('algorithm','backend','EMD_signal','config','rng','boundary','shortfall_policy')},
                                'selection':r.get('selection_config'),
                                'grid':r.get('grid')},sort_keys=True)
                    for r in records for name,info in r['decomposition'].items()}
    if len(configurations)>1:
        raise ValueError('output contains mixed decomposition methods or parameters; aggregate one run at a time')
    maxima=normalize_scores(records) if records else [0.0]*5
    result={'types':{'1':'SL','2':'CR','3':'EW','4':'PTC','5':'GY','6':'unclassified'},
            'score_maxima':maxima,'season_only':season_only,'records':records}
    target=Path(output)/('classification_june_october.json' if season_only else 'classification_all.json')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return target
