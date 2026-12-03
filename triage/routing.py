"""Road route from the patient to a hospital, and address search, for the
dispatch map.

The route comes from the public OSRM demo server, which routes over
OpenStreetMap roads. Addresses are looked up with OpenStreetMap's Nominatim
search. Both need internet and are meant for light demo use: the patient
location (or typed address) is sent to them, so use demo cases only. When the
route server cannot be reached, a straight line with a rough city driving
speed is used instead, and the route says so.

Set TRIAGE_ROUTING=offline to never call these services (the tests do).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.parse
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
# The demo server allows about one request a second: one retry after a pause.
ATTEMPTS = 2
RETRY_PAUSE_S = 1.0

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


OSRM_TABLE_URL = (
    "https://router.project-osrm.org/table/v1/driving/{points}?sources=0&annotations=duration"
)


def _fetch_json(url: str, timeout: float) -> dict:
    """GET `url` as JSON, trying again once after a short pause."""
    request = urllib.request.Request(url, headers={"User-Agent": "smart-triage-demo"})
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except (OSError, ValueError):
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(RETRY_PAUSE_S)
    raise OSError("unreachable")


def straight_minutes(start: Point, end: Point) -> float:
    return straight_line_km(start, end) / CITY_SPEED_KMH * 60


def parse_osrm_table(data: dict, count: int) -> list[float | None]:
    """Driving minutes from the first point to each of the `count` others."""
    if data.get("code") != "Ok":
        raise ValueError(f"no table: {data.get('code')}")
    row = data["durations"][0][1:]
    if len(row) != count:
        raise ValueError("table has the wrong size")
    return [None if seconds is None else seconds / 60 for seconds in row]


def travel_minutes(start: Point, ends: list[Point], timeout: float = 10.0) -> tuple[list[float], bool]:
    """Driving minutes from `start` to each point in `ends`, and whether they
    are by road. One request for all hospitals; any point the server cannot
    reach, or a failed request, gets the straight-line estimate."""
    estimates = [straight_minutes(start, end) for end in ends]
    if os.environ.get("TRIAGE_ROUTING") == "offline" or not ends:
        return estimates, False
    points = ";".join(f"{lon},{lat}" for lat, lon in [start, *ends])
    try:
        road = parse_osrm_table(_fetch_json(OSRM_TABLE_URL.format(points=points), timeout), len(ends))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return estimates, False
    return [r if r is not None else e for r, e in zip(road, estimates)], True


def road_route(start: Point, end: Point, timeout: float = 10.0) -> Route:
    """The driving route by road, or a straight-line estimate if that fails."""
    if os.environ.get("TRIAGE_ROUTING") == "offline":
        return straight_route(start, end)
    url = OSRM_URL.format(lat1=start[0], lon1=start[1], lat2=end[0], lon2=end[1])
    try:
        return parse_osrm(_fetch_json(url, timeout))
    except (OSError, ValueError, KeyError, TypeError):
        return straight_route(start, end)


def google_maps_url(start: Point, destination: str) -> str:
    """Google Maps directions from the patient to a named place, by car.

    Google shows its own route with live traffic, which this app cannot.
    """
    query = urllib.parse.urlencode({
        "api": 1,
        "origin": f"{start[0]},{start[1]}",
        "destination": destination,
        "travelmode": "driving",
    })
    return f"https://www.google.com/maps/dir/?{query}"


NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
# Jakarta and the edges of its neighbouring cities (lon, lat, lon, lat).
# Searches stay inside it, because all the hospitals are in Jakarta.
JAKARTA_VIEWBOX = "106.55,-5.95,107.15,-6.50"


@dataclass(frozen=True)
class Place:
    label: str   # full address as OpenStreetMap writes it
    point: Point


def parse_places(data: list) -> list[Place]:
    """Places from a Nominatim /search response, best match first."""
    return [
        Place(item["display_name"], (round(float(item["lat"]), 5), round(float(item["lon"]), 5)))
        for item in data
    ]


# Indonesian address abbreviations the search does not understand.
_ABBREVIATIONS = [
    (re.compile(r"\b(?:jl|jln)\b\.?", re.IGNORECASE), "Jalan "),
    (re.compile(r"\bjend\b\.?", re.IGNORECASE), "Jenderal "),
    (re.compile(r"\bgg\b\.?", re.IGNORECASE), "Gang "),
    (re.compile(r"\bno\b\.?\s*(?=\d)", re.IGNORECASE), ""),  # "No. 1" -> "1"
]


def tidy_address(query: str) -> str:
    """Spell out common abbreviations: "Jl. Jend. Sudirman No. 1" becomes
    "Jalan Jenderal Sudirman 1"."""
    for pattern, replacement in _ABBREVIATIONS:
        query = pattern.sub(replacement, query)
    return " ".join(query.split())


def search_address(query: str, limit: int = 5, timeout: float = 10.0) -> list[Place] | None:
    """Places in and around Jakarta matching an address, best match first.
    Empty when nothing matches; None when the search could not run.

    Nominatim allows about one search a second, so results should be cached.
    """
    query = tidy_address(query)
    if not query:
        return []
    if os.environ.get("TRIAGE_ROUTING") == "offline":
        return None
    params = urllib.parse.urlencode({
        "q": query,
        "format": "jsonv2",
        "limit": limit,
        "countrycodes": "id",
        "viewbox": JAKARTA_VIEWBOX,
        "bounded": 1,
    })
    try:
        return parse_places(_fetch_json(f"{NOMINATIM_URL}?{params}", timeout))
    except (OSError, ValueError, KeyError, TypeError):
        return None
