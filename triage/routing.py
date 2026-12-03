"""Road route from the patient to a hospital, for the dispatch map.

The route comes from the public OSRM demo server, which routes over
OpenStreetMap roads. It needs internet and is meant for light demo use, so the
patient location sent to it is the simulated one an operator clicks on the
map. When the server cannot be reached, a straight line with a rough city
driving speed is used instead, and the route says so.

Set TRIAGE_ROUTING=offline to never call the server (the tests do).
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from dataclasses import dataclass

OSRM_URL = (
    "https://router.project-osrm.org/route/v1/driving/"
    "{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson"
)
# Monas, central Jakarta: where the patient is until the operator clicks.
DEFAULT_PATIENT_LOCATION = (-6.1754, 106.8272)
# Rough average driving speed in Jakarta traffic, for the straight-line estimate.
CITY_SPEED_KMH = 25

Point = tuple[float, float]  # (latitude, longitude)


@dataclass(frozen=True)
class Route:
    points: list[Point]
    distance_km: float
    minutes: float
    on_roads: bool  # False: straight-line estimate, the route service failed


def straight_line_km(start: Point, end: Point) -> float:
    """Great-circle distance in kilometres."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*start, *end))
    a = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def straight_route(start: Point, end: Point) -> Route:
    km = straight_line_km(start, end)
    return Route([start, end], km, km / CITY_SPEED_KMH * 60, on_roads=False)


def parse_osrm(data: dict) -> Route:
    """The first route of an OSRM /route response with GeoJSON geometry."""
    if data.get("code") != "Ok" or not data.get("routes"):
        raise ValueError(f"no route: {data.get('code')}")
    route = data["routes"][0]
    points = [(lat, lon) for lon, lat in route["geometry"]["coordinates"]]
    return Route(points, route["distance"] / 1000, route["duration"] / 60, on_roads=True)


def road_route(start: Point, end: Point, timeout: float = 5.0) -> Route:
    """The driving route by road, or a straight-line estimate if that fails."""
    if os.environ.get("TRIAGE_ROUTING") == "offline":
        return straight_route(start, end)
    url = OSRM_URL.format(lat1=start[0], lon1=start[1], lat2=end[0], lon2=end[1])
    request = urllib.request.Request(url, headers={"User-Agent": "smart-triage-demo"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return parse_osrm(json.load(response))
    except (OSError, ValueError, KeyError, TypeError):
        return straight_route(start, end)
