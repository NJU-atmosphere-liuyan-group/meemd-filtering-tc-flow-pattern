"""Reusable array-level filtering API, independent of cyclone data files."""
import numpy as np
from .decomposition import Config, decompose_field, reconstruct_scales
from .selection import ScaleSelection, select_background


def filter_field(field, longitude, latitude, config=Config(), selection=ScaleSelection(), workers=1):
    """Filter a regular lon x lat array and return all scales plus selection details."""
    if np.iscomplexobj(field):raise ValueError('complex input is not supported')
    values=np.asarray(field,dtype=float)
    lon=np.asarray(longitude,dtype=float)
    lat=np.asarray(latitude,dtype=float)
    if values.ndim!=2 or values.shape!=(lon.size,lat.size):
        raise ValueError('field must have shape (longitude, latitude)')
    result,info=decompose_field(values,config,workers)
    components=reconstruct_scales(result)
    background,selected=select_background(components,selection,lon,lat)
    return {'result2':result,'components':components,'background':background,
            'longitude':lon,'latitude':lat,'decomposition':info,'selection':selected}
