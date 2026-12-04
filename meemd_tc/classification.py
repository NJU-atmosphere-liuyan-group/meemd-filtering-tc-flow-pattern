"""Tropical cyclone genesis pattern scoring and normalization.

Computes five synoptic pattern scores (SL, CR, EW, PTC, GY). Field input
order is latitude x longitude (the transpose of decomposition output).
Geodesic distances use WGS84. Scores are raw until a complete sample has
been processed and per-column maxima have been computed.
"""
import numpy as np
from pyproj import Geod
from scipy.interpolate import PchipInterpolator, RectBivariateSpline

try:
    from numba import njit as _njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False

GEOD = Geod(ellps="WGS84")
TYPES = ("SL", "CR", "EW", "PTC", "GY")
_GY_GEOD_CACHE: dict[tuple[int, float, bytes], dict[int, tuple]] = {}
_GY_EVAL_RADII = np.arange(100.0, 2001.0, 100.0)


if _HAS_NUMBA:
    @_njit
    def _gy_bin_means_nb(u, v, rr_row, sin_row, cos_row, bin_row, offset, y_lo, y_hi, x_lo, x_hi):
        sum_r = np.zeros(20, dtype=np.float64)
        sum_v = np.zeros(20, dtype=np.float64)
        cnt = np.zeros(20, dtype=np.int64)
        for iy in range(y_lo, y_hi):
            for ix in range(x_lo, x_hi):
                c = ix + offset
                b = bin_row[iy, c]
                if b >= 0:
                    sum_r[b] += rr_row[iy, c]
                    sum_v[b] += v[iy, ix] * sin_row[iy, c] - u[iy, ix] * cos_row[iy, c]
                    cnt[b] += 1
        radii = np.empty(20, dtype=np.float64)
        means = np.empty(20, dtype=np.float64)
        for b in range(20):
            if cnt[b] == 0:
                return False, radii, means
            inv = 1.0 / cnt[b]
            radii[b] = sum_r[b] * inv
            means[b] = sum_v[b] * inv
        return True, radii, means


def _gy_row_table(lon, lat, y):
    """Return cached shift-invariant WGS84 distance/azimuth/bin table for center latitude lat[y]."""
    nx = len(lon)
    dlon = float(lon[1] - lon[0])
    key = (nx, round(dlon, 10), np.asarray(lat, dtype=np.float64).tobytes())
    grid_cache = _GY_GEOD_CACHE.get(key)
    if grid_cache is None:
        if len(_GY_GEOD_CACHE) >= 4:
            _GY_GEOD_CACHE.clear()
        grid_cache = {}
        _GY_GEOD_CACHE[key] = grid_cache
    entry = grid_cache.get(y)
    if entry is None:
        dlon_arr = np.arange(-(nx - 1), nx, dtype=np.float64) * dlon
        glon, glat = np.meshgrid(dlon_arr, lat)
        az, _, rr = GEOD.inv(
            np.zeros_like(glon),
            np.full_like(glat, float(lat[y])),
            glon,
            glat,
        )
        rr_km = np.ascontiguousarray(rr / 1000.0, dtype=np.float64)
        rad = np.deg2rad(az)
        sin_az = np.ascontiguousarray(np.sin(rad), dtype=np.float64)
        cos_az = np.ascontiguousarray(np.cos(rad), dtype=np.float64)
        bins = np.full(rr_km.shape, -1, dtype=np.int8)
        valid = (rr_km >= 100.0) & (rr_km < 2100.0)
        bins[valid] = (np.floor(rr_km[valid] / 100.0).astype(np.int8) - 1)
        ys, xs = np.nonzero(valid)
        if ys.size:
            y_lo, y_hi = int(ys.min()), int(ys.max()) + 1
            dx_half = int(np.max(np.abs(xs - (nx - 1))))
        else:
            y_lo, y_hi, dx_half = 0, 0, 0
        entry = (rr_km, sin_az, cos_az, bins, y_lo, y_hi, dx_half)
        grid_cache[y] = entry
    return entry


def _index(grid, value):
    step = abs(float(grid[1] - grid[0]))
    index=int(np.argmin(np.abs(grid-value)))
    if abs(grid[index]-value)>step/2+1e-8:
        raise ValueError(f"{value} outside classification grid")
    return index


def _distance(lat0, lon0, lats, lons):
    return GEOD.inv(np.broadcast_to(lon0,np.shape(lons)), np.broadcast_to(lat0,np.shape(lats)), lons,lats)[2]/1000


def _point(lon,lat,y,x):
    return [float(lon[x]),float(lat[y])]


def score_sl(u,lon,lat,gen_lon,gen_lat):
    xi=_index(lon,gen_lon); res=lon[1]-lon[0]
    a=np.flatnonzero((u[:-2,xi]<0)&(u[2:,xi]>0))+1
    if not len(a): return {"score":0.0,"points":[]}
    diff=np.abs(lat[a]-gen_lat); yi=int(a[np.flatnonzero(diff==diff.min())[-1]])
    dist=float(_distance(gen_lat,gen_lon,lat[yi],lon[xi]))
    if dist>1500 or yi<=0 or yi>=len(lat)-1: return {"score":0.0,"points":[]}
    center=float(u[yi+1,xi]-u[yi-1,xi])
    def trace(direction):
        route=[(yi,xi,center)]
        for _ in range(1000):
            y,x,_=route[-1]; xx=x+direction
            if xx<0 or xx>=len(lon) or y<=1 or y>=len(lat)-2: break
            options=[]
            for yy in (y-1,y,y+1):
                value=0.0
                if u[yy+1,xx]>0 and u[yy-1,xx]<0:
                    value=float(u[yy+1,xx]-u[yy-1,xx])
                options.append(value)
            if sum(options)==0: break
            yy=y-1+int(np.argmax(options)); route.append((yy,xx,max(options)))
        return route[:int(1+12/res)]
    west=list(reversed(trace(-1))); east=trace(1)[1:]
    route=west+east
    score=float(np.mean([p[2] for p in route])*np.exp(-dist/1000)) if len(route)>1+6/res else 0.0
    return {"score":score,"points":[_point(lon,lat,y,x) for y,x,_ in route],"distance_km":dist}


def score_cr(u,lon,lat,gen_lon,gen_lat):
    xi=_index(lon,gen_lon); yi=_index(lat,gen_lat); res=lon[1]-lon[0]
    for j in range(int(1+10/res)):
        xx=xi-j
        if xx<0: break
        column=u[:,xx]
        lo=max(0,yi-int(5/res)); hi=min(len(lat),yi+int(5/res)+1)
        segment=column[lo:hi]
        if not (np.all(segment<0) and xx>0): break
    else: return {"score":0.0,"points":[]}
    if len(segment)==0 or not np.any(segment>0): return {"score":0.0,"points":[]}
    ymax=float(segment.max())
    candidates=np.flatnonzero((column>0)&(column==ymax))
    if not len(candidates): return {"score":0.0,"points":[]}
    cy=int(candidates[-1]); row=u[cy,:]
    a=np.flatnonzero((row[:-2]>0)&(row[2:]<0))+1
    if not len(a): return {"score":0.0,"points":[]}
    diff=np.abs(a-xx); cx=int(a[np.flatnonzero(diff==diff.min())[-1]])
    dist=float(_distance(gen_lat,gen_lon,lat[cy],lon[cx]))
    if dist>=1500 or cx<=0 or cx>=len(lon)-1: return {"score":0.0,"points":[]}
    center=float(u[cy,cx-1]-u[cy,cx+1])
    def trace(direction):
        route=[(cy,cx,center)]
        for _ in range(1000):
            y,x,_=route[-1]; yy=y+direction
            if yy<0 or yy>=len(lat) or x<=1 or x>=len(lon)-2: break
            options=[]
            for xx in (x-1,x,x+1):
                value=0.0
                if u[yy,xx-1]>0 and u[yy,xx+1]<0:
                    value=float(u[yy,xx-1]-u[yy,xx+1])
                options.append(value)
            if sum(options)==0: break
            xx=x-1+int(np.argmax(options));route.append((yy,xx,max(options)))
        return route[:int(1+6/res)]
    north=list(reversed(trace(-1)));south=trace(1)[1:];route=north+south
    score=float(np.mean([p[2] for p in route])*np.exp(-dist/1000)) if len(route)>=1+4/res else 0.0
    return {"score":score,"points":[_point(lon,lat,y,x) for y,x,_ in route],"distance_km":dist}


def score_ew(u,v,lon,lat,gen_lon,gen_lat):
    xi=_index(lon,gen_lon);yi=_index(lat,gen_lat);res=lon[1]-lon[0]
    hits=[]
    for y in range(max(0,yi-int(5/res)),min(len(lat),yi+int(5/res)+1)):
        for x in range(max(1,xi-int(5/res)),min(len(lon)-1,xi+int(10/res)+1)):
            nearby=u[max(0,y-int(1/res)):min(len(lat),y+int(1/res)+1),
                     max(0,x-int(1/res)):min(len(lon),x+int(1/res)+1)]
            if np.all(nearby<0) and v[y,x-1]<0 and v[y,x+1]>0:
                hits.append((y,x,float(v[y,x+1]-v[y,x-1])))
    if not hits:return {"score":0.0,"points":[]}
    distances=np.array([_distance(gen_lat,gen_lon,lat[y],lon[x]) for y,x,_ in hits])
    nearest=int(np.argmin(distances)); y,x,_=hits[nearest];dist=float(distances[nearest])
    score=float((v[y,x+1]-v[y,x-1])*np.exp(-dist/1000)) if dist<=1500 else 0.0
    return {"score":score,"points":[_point(lon,lat,y,x) for y,x,_ in hits],
            "endpoint":_point(lon,lat,y,x) if score else None,"distance_km":dist}


def score_ptc(slp,lon,lat,gen_lon,gen_lat,track):
    candidates=[p for p in track if p['lat']>gen_lat and 0<p['lon']<gen_lon and p['wind']>34]
    if not candidates:return {"score":0.0,"points":[]}
    distances=np.array([_distance(gen_lat,gen_lon,p['lat'],p['lon']) for p in candidates])
    i=int(np.argmin(distances)); p=candidates[i];dist=float(distances[i])
    if dist>=4000:return {"score":0.0,"points":[[p['lon'],p['lat']]]}
    if not min(lon)<=p['lon']<=max(lon) or not min(lat)<=p['lat']<=max(lat):
        raise ValueError('PTC path leaves selected grid; enlarge longitude/latitude bounds')
    count=int(np.floor(p['lat']-gen_lat+gen_lon-p['lon']))
    if count<=0:return {"score":0.0,"points":[[p['lon'],p['lat']]]}
    # Cubic bivariate spline interpolation along the path.
    spline=RectBivariateSpline(lat[::-1],lon,slp[::-1,:]-100000,kx=3,ky=3)
    path_lat=np.linspace(gen_lat,p['lat'],count+1)
    path_lon=np.linspace(gen_lon,p['lon'],count+1)
    values=spline.ev(path_lat,path_lon)
    coefficient=np.fft.fft(values)[1]/len(values)
    return {"score":float(4*abs(coefficient)**2),"points":[[p['lon'],p['lat']]],"distance_km":dist}


def score_gy(u,v,lon,lat,gen_lon,gen_lat,scale=1):
    xi=_index(lon,gen_lon);yi=_index(lat,gen_lat);res=lon[1]-lon[0]
    winners=[]
    jump=max(1,int(round(1/res)))
    reach=int(20/res)
    nx=len(lon)
    regular_lon=nx>=2 and np.allclose(np.diff(lon),res,rtol=1e-6,atol=1e-9)
    if regular_lon:
        u_c=np.ascontiguousarray(u,dtype=np.float64)
        v_c=np.ascontiguousarray(v,dtype=np.float64)
        xs=range(max(0,xi-reach),min(nx,xi+reach+1),jump)
        for y in range(max(0,yi-reach),min(len(lat),yi+reach+1),jump):
            rr_row,sin_row,cos_row,bin_row,y_lo,y_hi,dx_half=_gy_row_table(lon,lat,y)
            if y_lo==y_hi:continue
            for x in xs:
                offset=(nx-1)-x
                x_lo=max(0,x-dx_half);x_hi=min(nx,x+dx_half+1)
                if _HAS_NUMBA:
                    ok,radii,means=_gy_bin_means_nb(
                        u_c,v_c,rr_row,sin_row,cos_row,bin_row,offset,y_lo,y_hi,x_lo,x_hi)
                    if not ok:continue
                else:
                    sub_b=bin_row[y_lo:y_hi,x_lo+offset:x_hi+offset]
                    m=sub_b>=0
                    if not np.any(m):continue
                    b_flat=sub_b[m]
                    cnt=np.bincount(b_flat,minlength=20)
                    if np.any(cnt==0):continue
                    sub_r=rr_row[y_lo:y_hi,x_lo+offset:x_hi+offset][m]
                    sub_vt=(v_c[y_lo:y_hi,x_lo:x_hi]*sin_row[y_lo:y_hi,x_lo+offset:x_hi+offset]
                            -u_c[y_lo:y_hi,x_lo:x_hi]*cos_row[y_lo:y_hi,x_lo+offset:x_hi+offset])[m]
                    radii=np.bincount(b_flat,weights=sub_r,minlength=20)/cnt
                    means=np.bincount(b_flat,weights=sub_vt,minlength=20)/cnt
                try:values=PchipInterpolator(radii,means)(_GY_EVAL_RADII)
                except ValueError:continue
                speed=float(np.mean(values[8:12]))
                if np.all(values>0) and speed>8*scale:winners.append((speed,y,x))
    else:
        grid_lon,grid_lat=np.meshgrid(lon,lat)
        for x in range(max(0,xi-reach),min(nx,xi+reach+1),jump):
            for y in range(max(0,yi-reach),min(len(lat),yi+reach+1),jump):
                az,_,rr=GEOD.inv(np.full(grid_lon.shape,lon[x]),np.full(grid_lat.shape,lat[y]),grid_lon,grid_lat)
                rr=rr/1000; rad=np.deg2rad(az)
                vt=v*np.sin(rad)-u*np.cos(rad)
                means=[];radii=[]
                for n in range(1,21):
                    mask=(rr>=n*100)&(rr<(n+1)*100)
                    if not np.any(mask):break
                    radii.append(float(rr[mask].mean()));means.append(float(vt[mask].mean()))
                if len(means)!=20:continue
                try:values=PchipInterpolator(radii,means)(_GY_EVAL_RADII)
                except ValueError:continue
                speed=float(np.mean(values[8:12]))
                if np.all(values>0) and speed>8*scale:winners.append((speed,y,x))
    if not winners:return {"score":0.0,"points":[]}
    speed,y,x=max(winners,key=lambda item:item[0])
    dist=float(_distance(gen_lat,gen_lon,lat[y],lon[x]))
    return {"score":float(speed*np.exp(-dist/1000)),"points":[_point(lon,lat,y,x)],"distance_km":dist}


def classify_case(u,v,slp,lon,lat,gen_lon,gen_lat,track=(),gy_scale=0.85):
    """Return raw scores and feature locations. Input arrays are lat x lon."""
    u=np.asarray(u);v=np.asarray(v);slp=np.asarray(slp)
    if u.shape!=v.shape or u.shape!=slp.shape or u.shape!=(len(lat),len(lon)):
        raise ValueError('fields and coordinate grids do not match')
    results={"SL":score_sl(u,lon,lat,gen_lon,gen_lat),
             "CR":score_cr(u,lon,lat,gen_lon,gen_lat),
             "EW":score_ew(u,v,lon,lat,gen_lon,gen_lat),
             "PTC":score_ptc(slp,lon,lat,gen_lon,gen_lat,track),
             "GY":score_gy(u,v,lon,lat,gen_lon,gen_lat,scale=gy_scale)}
    scores=[float(results[name]['score']) for name in TYPES]
    if not np.all(np.isfinite(scores)) or min(scores)<0:raise ValueError('invalid score')
    return {"scores":scores,"features":results}


def normalize_scores(records):
    """Normalize each pattern type by its sample maximum; assign type 6 if all zero."""
    if not records:raise ValueError('no classification records')
    scores=np.array([r['scores'] for r in records],dtype=float)
    maxima=scores.max(axis=0)
    scaled=np.divide(scores,maxima,out=np.zeros_like(scores),where=maxima>0)
    for row,record in enumerate(records):
        record['scaled_scores']=scaled[row].tolist()
        record['type']=int(np.argmax(scaled[row])+1) if scaled[row].max()>0 else 6
    return maxima.tolist()
