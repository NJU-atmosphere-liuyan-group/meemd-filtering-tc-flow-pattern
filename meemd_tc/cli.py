"""Command-line entry point for case, year, range and aggregate processing."""
import argparse
import json
from pathlib import Path
from .data import GridSpec,genesis_records
from .decomposition import Config
from .pipeline import aggregate,run_case
from .selection import ScaleSelection


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tc-root',type=Path)
    parser.add_argument('--ibtracs',type=Path)
    parser.add_argument('--genesis-root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--start-year',type=int)
    parser.add_argument('--end-year',type=int)
    parser.add_argument('--case-index',type=int)
    parser.add_argument('--pairs',type=int,default=200)
    parser.add_argument('--backend',choices=('pyemd','fixed_sift'),default='fixed_sift')
    parser.add_argument('--noise-std',type=float,default=0.2)
    parser.add_argument('--sift-iterations',type=int,default=10)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seed',type=int,default=173)
    parser.add_argument('--latitude-imfs',type=int)
    parser.add_argument('--longitude-imfs',type=int)
    parser.add_argument('--lon-min',type=float,default=90.0)
    parser.add_argument('--lon-max',type=float,default=189.5)
    parser.add_argument('--lat-min',type=float,default=-5.5)
    parser.add_argument('--lat-max',type=float,default=44.0)
    parser.add_argument('--stride',type=int,default=2,help='step on the source ERA grid')
    scale_group=parser.add_mutually_exclusive_group()
    scale_group.add_argument('--scales',default=None,help='one-based scale indices; defaults to 4,5,6')
    scale_group.add_argument('--min-wavelength-km',type=float)
    parser.add_argument('--min-long-fraction',type=float,default=0.5)
    parser.add_argument('--additional',action='store_true')
    parser.add_argument('--aggregate',action='store_true')
    parser.add_argument('--aggregate-only',action='store_true')
    args=parser.parse_args(argv)
    if args.aggregate_only:
        print(aggregate(args.output));print(aggregate(args.output,season_only=True))
        return
    if any(getattr(args,name) is None for name in ('tc_root','ibtracs','genesis_root','start_year')):
        parser.error('--tc-root, --ibtracs, --genesis-root and --start-year are required for case processing')
    config=Config(backend=args.backend,pairs=args.pairs,noise_std=args.noise_std,
                  sift_iterations=args.sift_iterations,seed=args.seed,
                  latitude_imfs=args.latitude_imfs,longitude_imfs=args.longitude_imfs)
    grid=GridSpec(args.lon_min,args.lon_max,args.lat_min,args.lat_max,args.stride)
    if args.min_wavelength_km is None:
        try:indices=tuple(int(item.strip()) for item in (args.scales or '4,5,6').split(','))
        except ValueError:parser.error('--scales must be comma-separated integers')
        selection=ScaleSelection(indices=indices)
    else:
        selection=ScaleSelection(mode='wavelength',min_wavelength_km=args.min_wavelength_km,
                                 min_long_energy_fraction=args.min_long_fraction)
    end=args.end_year or args.start_year
    if args.case_index is not None and end!=args.start_year:
        parser.error('--case-index requires one year')
    if args.start_year>end:parser.error('start year is after end year')
    for year in range(args.start_year,end+1):
        records=genesis_records(args.genesis_root,year,args.additional)
        for record in records:
            index=record['index']
            if args.case_index is not None and index!=args.case_index:continue
            if not grid.lon_min<=record['lon']<=grid.lon_max or not grid.lat_min<=record['lat']<=grid.lat_max:
                print(json.dumps({'year':year,'index':index,'skipped':'genesis outside selected grid'}),flush=True)
                continue
            try:
                result=run_case(args.tc_root,args.genesis_root,args.ibtracs,year,index,args.output,
                                config,args.workers,args.additional,selection,grid)
            except ValueError as e:
                if 'first 72 hours' in str(e):
                    print(json.dumps({'year':year,'index':index,'skipped':str(e)}),flush=True)
                    continue
                raise
            print(json.dumps({'year':year,'index':index,'name':record['name'],'scores':result['scores']}),flush=True)
    if args.aggregate:
        print(aggregate(args.output));print(aggregate(args.output,season_only=True))


if __name__=='__main__':main()
