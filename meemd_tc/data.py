"""Read ERA-style NetCDF grids, genesis records, and IBTrACS track data."""
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import h5py
import numpy as np

@dataclass(frozen=True)
class GridSpec:
    lon_min: float = 90.0
    lon_max: float = 189.5
    lat_min: float = -5.5
    lat_max: float = 44.0
    stride: int = 2

    def __post_init__(self):
        if not all(np.isfinite(v) for v in (self.lon_min,self.lon_max,self.lat_min,self.lat_max)):
            raise ValueError('grid bounds must be finite')
        if self.lon_min>=self.lon_max or self.lat_min>=self.lat_max:
            raise ValueError('grid bounds must be increasing')
        if isinstance(self.stride,bool) or not isinstance(self.stride,int) or self.stride<1:
            raise ValueError('grid stride must be a positive integer')


def _grid_slice(values,lower,upper,stride,name):
    indices=np.flatnonzero((values>=lower-1e-8)&(values<=upper+1e-8))
    if len(indices)<4 or not np.all(np.diff(indices)==1):
        raise ValueError(f'{name} bounds do not select a contiguous grid of at least four points')
    chosen=indices[::stride]
    if len(chosen)<4:raise ValueError(f'{name} stride leaves fewer than four points')
    return slice(int(chosen[0]),int(chosen[-1])+1,stride)


def genesis_records(root,year,additional=False):
    suffix='_add' if additional else ''
    path=Path(root)/str(year)/f'TC_Genesis_Info{year}{suffix}.txt'
    records=[]
    with path.open(newline='',encoding='utf-8-sig') as handle:
        next(handle)
        for index,row in enumerate(csv.reader(handle),start=1):
            if not row:continue
            if len(row)!=5:raise ValueError(f'{path}: expected 5 data columns on row {index}')
            name,lon,lat,wind,time=row
            parsed=datetime.strptime(time,'%Y-%m-%d-%H').replace(tzinfo=timezone.utc)
            records.append({'index':index,'name':name,'lon':float(lon),'lat':float(lat),
                            'wind':float(wind),'time':parsed})
    return records


def _read_slice(path,name,time,pressure=False,grid=GridSpec()):
    with h5py.File(path,'r') as f:
        all_lon=f['longitude'][:];all_lat=f['latitude'][:]
        lon_slice=_grid_slice(all_lon,grid.lon_min,grid.lon_max,grid.stride,'longitude')
        lat_slice=_grid_slice(all_lat,grid.lat_min,grid.lat_max,grid.stride,'latitude')
        stamps=f['valid_time'][:]
        target=int(time.timestamp())
        match=np.flatnonzero(stamps==target)
        if len(match)!=1:raise ValueError(f'{name} timestamp {time} missing or duplicated in {path}')
        if pressure:
            levels=f['pressure_level'][:]
            idx=np.flatnonzero(np.isclose(levels,850))
            if len(idx)!=1:raise ValueError(f'850 hPa missing in {path}')
            values=f[name][int(match[0]),int(idx[0]),lat_slice,lon_slice]
        else:
            values=f[name][int(match[0]),lat_slice,lon_slice]
        lon=all_lon[lon_slice];lat=all_lat[lat_slice]
    values=np.asarray(values,dtype=np.float64).T
    if values.shape!=(len(lon),len(lat)) or not np.all(np.isfinite(values)):
        raise ValueError(f'bad {name} field in {path}')
    return values,lon,lat


def read_wind(root,time,name,grid=GridSpec()):
    path=Path(root)/str(time.year)/f'{time.year}{time.month:02d}.nc'
    return _read_slice(path,name,time,pressure=True,grid=grid)


def read_slp(root,time,grid=GridSpec()):
    path=Path(root)/str(time.year)/f'{time.year}_sfc.nc'
    return _read_slice(path,'msl',time,grid=grid)


def read_case(root,record,grid=GridSpec()):
    """850 hPa u/v and SLP mean(-72 h,-66 h), all lon x lat."""
    t=record['time']
    if (t-datetime(t.year,1,1,tzinfo=timezone.utc)).total_seconds()<72*3600:
        raise ValueError('genesis in first 72 hours of year; skipped')
    fields={}
    for name in ('u','v'):
        a,lon,lat=read_wind(root,t-timedelta(hours=72),name,grid)
        b,lon2,lat2=read_wind(root,t-timedelta(hours=66),name,grid)
        if not(np.array_equal(lon,lon2) and np.array_equal(lat,lat2)):
            raise ValueError('wind coordinate mismatch')
        fields[name]=(a+b)/2
    slp_a,lon3,lat3=read_slp(root,t-timedelta(hours=72),grid)
    slp_b,lon4,lat4=read_slp(root,t-timedelta(hours=66),grid)
    if not(np.array_equal(lon,lon3) and np.array_equal(lat,lat3)
           and np.array_equal(lon,lon4) and np.array_equal(lat,lat4)):
        raise ValueError('SLP coordinate mismatch')
    fields['slp']=(slp_a+slp_b)/2
    return fields,lon,lat


def load_track_at(ibtracs_path,time):
    """IBTrACS USA positions and wind at genesis minus 69 hours."""
    target=time-timedelta(hours=69)
    epoch=datetime(1858,11,17,tzinfo=timezone.utc)
    days=(target-epoch).total_seconds()/86400
    with h5py.File(ibtracs_path,'r') as f:
        stamps=f['time'][:]
        mask=np.isclose(stamps,days,atol=1/86400,rtol=0)
        rows,cols=np.nonzero(mask)
        lats=f['usa_lat'][:];lons=f['usa_lon'][:];winds=f['usa_wind'][:]
    return [{'lat':float(lats[i,j]),'lon':float(lons[i,j]),'wind':float(winds[i,j])}
            for i,j in zip(rows,cols) if lats[i,j]>-9000 and lons[i,j]>-9000]
