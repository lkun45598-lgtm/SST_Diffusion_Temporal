"""Time coordinates are integer hours since 1970-01-01 UTC. Stop times are exclusive."""

import numpy as np

H, W = 701, 951
DEV = ("2023-07", "2023-10", "2024-01", "2024-03")


def hr(time):
    return int(np.datetime64(time, "h").astype(np.int64))


END = 475536
assert END == hr("2024-04")


def doy(hour):
    day = np.datetime64(int(hour), "h").astype("datetime64[D]")
    return 1 + int((day - day.astype("datetime64[Y]")).astype(np.int64))


def check_hour(hour):
    if not hr("2019-01") <= hour < END:
        raise ValueError("Hour outside the study period")
    if hour >= hr("2023-07") and not any(hr(m) <= hour < hr(m) + 744 for m in DEV):
        raise ValueError("Expected a training or development month")
