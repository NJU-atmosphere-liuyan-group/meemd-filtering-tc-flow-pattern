"""Filter any regular-grid 2D field from a small NPZ interchange file."""
import argparse
import json
from pathlib import Path
import numpy as np
from .api import filter_field
from .decomposition import Config
from .selection import ScaleSelection


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='NPZ with field, longitude, latitude arrays')
    parser.add_argument('--output',type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--scales',help='one-based reconstructed scale numbers, e.g. 4,5,6')
    group.add_argument('--min-wavelength-km',type=float,help='spectral long-wave cutoff')
    parser.add_argument('--min-long-fraction',type=float,default=0.5)
    parser.add_argument('--pairs',type=int,default=200)
    parser.add_argument('--backend',choices=('pyemd','fixed_sift'),default='fixed_sift')
    parser.add_argument('--noise-std',type=float,default=0.2)
    parser.add_argument('--sift-iterations',type=int,default=10)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--seed',type=int,default=173)
    parser.add_argument('--latitude-imfs',type=int)
    parser.add_argument('--longitude-imfs',type=int)
    args=parser.parse_args(argv)
    if args.input.resolve()==args.output.resolve():parser.error('input and output must differ')
    config=Config(backend=args.backend,pairs=args.pairs,noise_std=args.noise_std,
                  sift_iterations=args.sift_iterations,seed=args.seed,
                  latitude_imfs=args.latitude_imfs,longitude_imfs=args.longitude_imfs)
    if args.scales:
        try:indices=tuple(int(item.strip()) for item in args.scales.split(','))
        except ValueError:parser.error('--scales must be comma-separated integers')
        selection=ScaleSelection(indices=indices)
    else:
        selection=ScaleSelection(mode='wavelength',min_wavelength_km=args.min_wavelength_km,
                                 min_long_energy_fraction=args.min_long_fraction)
    with np.load(args.input) as source:
        output=filter_field(source['field'],source['longitude'],source['latitude'],config,selection,args.workers)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('wb') as handle:
        np.savez_compressed(handle,result2=output['result2'],components=output['components'],
                            background=output['background'],longitude=output['longitude'],
                            latitude=output['latitude'],
                            metadata_json=json.dumps({'decomposition':output['decomposition'],
                                                      'selection':output['selection']}))
    print(json.dumps({'output':str(args.output),'shape':list(output['background'].shape),
                      'selected_scales':output['selection']['selected_scales']}))


if __name__=='__main__':main()
