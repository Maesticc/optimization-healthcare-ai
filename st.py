import logging
import re
from datetime import datetime
from pathlib import Path

import folium
import streamlit as st
from streamlit_folium import st_folium

from triage.hospitals import (
    MAX_SPECIALIST_DETOUR_MIN,
    SPECIALTIES,
    extra_minutes,
    find_hospital,
    is_downgrade,
    load_hospitals,
    nearest_emergency,
    nearest_specialist,
    needed_specialty,
)
from triage.model_settings import APP_MODEL, APP_MODEL_REVISION
from triage.routing import (
    DEFAULT_PATIENT_LOCATION,
    google_maps_url,
    road_route,
    search_address,
    travel_minutes,
)
from triage.safety import (
    HIGH,
    LOW,
    MEDIUM,
    RISK_LEVELS,
    SEVERITY,
    assess,
    input_error,
)

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Smart Triage",
    page_icon="🚑",
    layout="centered"
)

APP_DIR = Path(__file__).resolve().parent
HOSPITALS_PATH = APP_DIR / "data" / "hospitals.json"

DISCLAIMER = (
    "This tool is a clinical decision-support aid only. It does not replace "
    "assessment by qualified medical personnel. Always confirm the risk level "
    "with a trained clinician before acting on any recommendation."
)

RISK_DISPLAY = {
    HIGH: "🔴 HIGH",
    MEDIUM: "🟠 MEDIUM",
    LOW: "🟢 LOW",
    None: "⚪ Not set",
}

# Who decided the final risk level.
SOURCE_MODEL = "AI model"
SOURCE_SAFETY = "safety rules"
SOURCE_CLINICIAN = "clinician"
SOURCE_NONE = "nobody yet (manual triage)"


@st.cache_resource(
    show_spinner="Loading triage model (the first start downloads about 490 MB)..."
)
def load_model():
    """Load the model once per server process.

    A failure is cached too (as None), so a missing model or an out-of-memory
    load is not retried on every click; the Retry button clears this cache.
    Without a model the app keeps working in manual-triage mode: red-flag
    rules still run and a clinician sets the risk level.
    """
    try:
        # Imported here so the heavy torch import only happens once.
        from triage.model import TriageModel

        return TriageModel(APP_MODEL, revision=APP_MODEL_REVISION)
    except Exception:
        logger.exception("Failed to load triage model %s", APP_MODEL)
        return None


model = load_model()


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------

PATIENT_DEFAULTS = {
    "patient": None,       # {"name": ..., "symptoms": ...}
    "assessment": None,    # triage.safety.Assessment
    "risk": None,          # final risk level used for dispatch
    "risk_source": None,   # SOURCE_* constant
    "hospital_id": None,   # recommended hospital id, or None
    "dispatched": False,
    "notice": None,        # one-off error shown on the result page
    "address_results": [],  # places found by the last address search
}

# Where the patient location came from.
FROM_DEFAULT = "default"
FROM_DEVICE = "device"
FROM_ADDRESS = "address"
FROM_MAP = "map"

if "hospitals" not in st.session_state:
    st.session_state.hospitals = load_hospitals(HOSPITALS_PATH)

if "log" not in st.session_state:
    st.session_state.log = []

# This device's location, asked from the browser once per session.
if "device_location" not in st.session_state:
    st.session_state.device_location = None
    st.session_state.device_status = "pending"  # then "found" or "failed"


def start_location():
    """A new patient starts at this device's location, else at Monas."""
    if st.session_state.device_location:
        return {
            "location": st.session_state.device_location,
            "location_source": FROM_DEVICE,
            "location_label": None,
        }
    return {
        "location": DEFAULT_PATIENT_LOCATION,
        "location_source": FROM_DEFAULT,
        "location_label": None,
    }


for key, value in {**PATIENT_DEFAULTS, **start_location()}.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_patient():
    for key, value in {**PATIENT_DEFAULTS, **start_location()}.items():
        st.session_state[key] = value


def get_hospital(hospital_id):
    for hospital in st.session_state.hospitals:
        if hospital.id == hospital_id:
            return hospital
    return None


def set_risk(risk, source):
    """Set the final risk level and recompute the recommended hospital.

    Any earlier dispatch acknowledgement and notice are cleared, because they
    referred to a different decision. Always called before the checkbox is
    drawn in a script run (or from a callback), as Streamlit requires.
    """
    st.session_state.risk = risk
    st.session_state.risk_source = source
    hospital = (
        find_hospital(
            risk, st.session_state.hospitals, minutes_to_hospitals()[0],
            specialty=patient_specialty(),
        )
        if risk else None
    )
    st.session_state.hospital_id = hospital.id if hospital else None
    st.session_state["dispatch_ack"] = False
    st.session_state.notice = None


def patient_specialty():
    """The specialist hospital type the patient's red flags call for, if any."""
    a = st.session_state.assessment
    return needed_specialty(a.red_flags, a.caution_flags) if a else None


def move_patient(point, source, label=None):
    """Set the patient location; the recommended hospital follows it."""
    st.session_state.location = tuple(point)
    st.session_state.location_source = source
    st.session_state.location_label = label
    if st.session_state.patient and not st.session_state.dispatched:
        set_risk(st.session_state.risk, st.session_state.risk_source)


def add_log(event, detail=""):
    patient = st.session_state.patient
    st.session_state.log.append({
        "time": datetime.now().strftime("%H:%M:%S"),
        "patient": patient["name"] if patient else "",
        "event": event,
        "detail": detail,
    })


def reset_simulation():
    st.session_state.hospitals = load_hospitals(HOSPITALS_PATH)
    st.session_state.log = []
    reset_patient()


def dispatch_patient():
    """Button callback: admit the patient to the recommended hospital.

    Page changes run as callbacks (not st.rerun) so the script only runs once
    per click.
    """
    risk = st.session_state.risk
    hospital = get_hospital(st.session_state.hospital_id)
    # Re-check capacity in case it changed since assessment.
    if hospital is None or not hospital.can_handle(risk):
        set_risk(risk, st.session_state.risk_source)
        st.session_state.notice = (
            "❌ That hospital is no longer available. "
            "The recommendation has been updated."
        )
        return
    hospital.admit(risk)
    st.session_state.dispatched = True
    who = st.session_state.get("operator_name", "").strip() or "unnamed operator"
    route = cached_route(st.session_state.location, hospital.location)
    add_log(
        "Dispatched",
        f"{risk} → {hospital.name}, {route.distance_km:.1f} km / "
        f"~{route.minutes:.0f} min; confirmed by {who} "
        "(self-reported, not verified)",
    )


class RouteServiceDown(Exception):
    """Raised inside a cached function so a fallback result is not cached."""

    def __init__(self, fallback):
        super().__init__("route service unavailable")
        self.fallback = fallback


@st.cache_data(ttl=3600, show_spinner="Finding the route...")
def _road_route(start, end):
    route = road_route(start, end)
    if not route.on_roads:
        raise RouteServiceDown(route)
    return route


@st.cache_data(ttl=3600, show_spinner="Checking travel times...")
def _travel(start, ends):
    minutes, on_roads = travel_minutes(start, list(ends))
    if not on_roads:
        raise RouteServiceDown((minutes, on_roads))
    return minutes, on_roads


def cached_route(start, end):
    """Road route, cached; a straight-line fallback is retried next time."""
    try:
        return _road_route(tuple(start), tuple(end))
    except RouteServiceDown as down:
        return down.fallback


def cached_travel(start, ends):
    try:
        return _travel(tuple(start), tuple(tuple(end) for end in ends))
    except RouteServiceDown as down:
        return down.fallback


def minutes_to_hospitals():
    """Driving minutes from the patient to every hospital, by hospital id, and
    whether they are by road (False: straight-line estimates)."""
    hospitals = st.session_state.hospitals
    minutes, on_roads = cached_travel(
        tuple(st.session_state.location), tuple(tuple(h.location) for h in hospitals)
    )
    return {h.id: m for h, m in zip(hospitals, minutes)}, on_roads


@st.cache_data(ttl=24 * 3600, show_spinner="Searching the address...")
def _search(query):
    places = search_address(query)
    if places is None:
        raise RouteServiceDown(None)
    return places


def cached_search(query):
    """Places matching an address; None when the search service is down."""
    try:
        return _search(query.strip())
    except RouteServiceDown:
        return None


# Asks the browser for this device's location. The browser shows a permission
# prompt; the answer comes back as the "found" or "failed" value.
GEOLOCATION_JS = """
export default function (component) {
    const { setStateValue } = component;
    if (!navigator.geolocation) {
        setStateValue("failed", "this browser cannot share its location");
        return;
    }
    navigator.geolocation.getCurrentPosition(
        (position) => setStateValue(
            "found", [position.coords.latitude, position.coords.longitude]
        ),
        (error) => setStateValue("failed", error.message || "location unavailable"),
        { timeout: 15000, maximumAge: 300000 },
    );
}
"""
_device_location = st.components.v2.component("device_location", js=GEOLOCATION_JS)


def ask_device_location():
    """Ask once per session; a new patient then starts at this location."""
    if st.session_state.device_status != "pending":
        return
    result = _device_location(
        key="device_location_widget",
        on_found_change=lambda: None,
        on_failed_change=lambda: None,
    )
    found, failed = result.get("found"), result.get("failed")
    if found:
        point = (round(found[0], 5), round(found[1], 5))
        st.session_state.device_location = point
        st.session_state.device_status = "found"
        if st.session_state.location_source == FROM_DEFAULT:
            move_patient(point, FROM_DEVICE)
    elif failed:
        st.session_state.device_status = "failed"
        st.session_state.device_error = str(failed)


def route_map(hospital, key, clickable):
    """Map with the patient, the hospital and the route between them.

    With `clickable`, a click on the map moves the patient there.
    """
    start, end = st.session_state.location, hospital.location
    route = cached_route(start, end)

    m = folium.Map(location=start, zoom_start=13)
    folium.Marker(
        start, tooltip="Patient", icon=folium.Icon(color="red", icon="user", prefix="fa")
    ).add_to(m)
    for other in st.session_state.hospitals:
        if other.id != hospital.id:
            folium.CircleMarker(
                other.location, radius=6, fill=True, fill_opacity=0.7,
                color="#7c3aed" if other.specialty else "#6b7280",
                tooltip=f"{other.name} ({other.class_label})",
            ).add_to(m)
    folium.Marker(
        end, tooltip=f"{hospital.name} ({hospital.class_label})",
        icon=folium.Icon(color="blue", icon="hospital", prefix="fa"),
    ).add_to(m)
    folium.PolyLine(
        route.points, weight=5, opacity=0.8,
        color="#2563eb" if route.on_roads else "#6b7280",
        dash_array=None if route.on_roads else "8",
    ).add_to(m)
    m.fit_bounds([start, end], padding=(30, 30))

    # Clicks rerun the app only on the map where they move the patient.
    out = st_folium(
        m, height=380, key=key, use_container_width=True,
        returned_objects=["last_clicked"] if clickable else [],
    )
    clicked = (out or {}).get("last_clicked")
    if clickable and clicked:
        point = (round(clicked["lat"], 5), round(clicked["lng"], 5))
        if point != tuple(st.session_state.location):
            move_patient(point, FROM_MAP)
            st.rerun()

    if route.on_roads:
        st.caption(
            f"🚑 **{route.distance_km:.1f} km** by road, about "
            f"**{route.minutes:.0f} min** by car without traffic "
            "(route: OSRM, © OpenStreetMap contributors)."
        )
    else:
        st.caption(
            f"🚑 About **{route.distance_km:.1f} km** in a straight line, roughly "
            f"**{route.minutes:.0f} min** in city traffic. The route service "
            "could not be reached, so this is only an estimate."
        )
    st.link_button(
        "🗺️ Open this route in Google Maps (live traffic)",
        google_maps_url(start, f"{hospital.name}, Jakarta"),
        width="stretch",
    )
    return route


def md_escape(text):
    """Escape user text so it is shown literally inside st.markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~<])", r"\\\1", text)


def location_caption():
    """One line saying where the patient location comes from."""
    source = st.session_state.location_source
    if source == FROM_DEVICE:
        return "📍 Using this device's location."
    if source == FROM_ADDRESS:
        return f"📍 Address: {md_escape(st.session_state.location_label)}"
    if source == FROM_MAP:
        return "📍 Set by clicking the map."
    if st.session_state.device_status == "failed":
        reason = md_escape(st.session_state.get("device_error", ""))
        return f"📍 Default location (Monas): this device's location is unavailable ({reason})."
    return "📍 Default location (Monas). Allow location access in the browser to start here."


def choose_address():
    """Selectbox callback: move the patient to another search match."""
    place = st.session_state.address_results[st.session_state.address_choice]
    move_patient(place.point, FROM_ADDRESS, place.label)


def location_controls():
    """Where the patient is: device location, an address search, or a map click."""
    st.caption(location_caption())
    with st.form("address_search", border=False):
        col1, col2 = st.columns([4, 1], vertical_alignment="bottom")
        query = col1.text_input(
            "Search an address",
            placeholder="e.g. Jl. Jend. Sudirman No. 1",
            label_visibility="collapsed",
            key="address_query",
        )
        searched = col2.form_submit_button("🔍 Search", width="stretch")
    if searched and query.strip():
        places = cached_search(query)
        if places is None:
            st.warning("The address search is unavailable right now. Click the map instead.")
        elif not places:
            st.warning("No place in Jakarta matches that address. Try a street or landmark name.")
        else:
            st.session_state.address_results = places
            st.session_state.address_choice = 0
            move_patient(places[0].point, FROM_ADDRESS, places[0].label)
            st.rerun()

    results = st.session_state.address_results
    if st.session_state.location_source == FROM_ADDRESS and len(results) > 1:
        st.selectbox(
            "Not the right place? Other matches",
            range(len(results)),
            format_func=lambda i: results[i].label,
            key="address_choice",
            on_change=choose_address,
        )
    if st.session_state.device_location and st.session_state.location_source != FROM_DEVICE:
        st.button(
            "📍 Use this device's location",
            on_click=move_patient,
            args=(st.session_state.device_location, FROM_DEVICE),
        )
    st.caption(
        "Click the map to fine-tune the location. Address search: Nominatim, "
        "© OpenStreetMap contributors (the typed address is sent to it)."
    )


def specialist_note(risk, hospital, minutes):
    """Why a specialist hospital was, or was not, chosen."""
    specialty = patient_specialty()
    if not specialty or risk == LOW:
        return
    label = SPECIALTIES[specialty]
    if hospital.specialty == specialty:
        note = (
            f"🩺 Specialist hospital for {label} (about {minutes[hospital.id]:.0f} min), "
            "chosen because of: " + ", ".join(st.session_state.assessment.red_flags) + "."
        )
        general = find_hospital(risk, st.session_state.hospitals, minutes)
        if general is not None:
            note += (
                f" The nearest suitable general hospital, {general.name}, is about "
                f"{minutes[general.id]:.0f} min away."
            )
        st.info(note)
        return
    specialist = nearest_specialist(specialty, risk, st.session_state.hospitals, minutes)
    if specialist is None:
        st.caption(f"No specialist hospital for {label} has a free bed, so a general hospital was chosen.")
    else:
        extra = extra_minutes(specialist, hospital, minutes)
        st.caption(
            f"The specialist hospital for {label} ({specialist.name}) is about "
            f"{extra:.0f} min farther, more than {MAX_SPECIALIST_DETOUR_MIN} min, "
            "so the nearer hospital was chosen."
        )


def nearest_emergency_list(hospital):
    """The three closest general emergency departments, for first treatment."""
    minutes, on_roads = minutes_to_hospitals()
    lines = []
    for h in nearest_emergency(st.session_state.hospitals, minutes):
        mark = " ← recommended" if hospital and h.id == hospital.id else ""
        lines.append(f"- {h.name} ({h.class_label}): about {minutes[h.id]:.0f} min{mark}")
    st.markdown("**🚨 Nearest emergency departments** (for first treatment)\n" + "\n".join(lines))
    if not on_roads:
        st.caption("Straight-line estimates: the route service could not be reached.")


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------

st.markdown(
    """
    <h1 style='text-align: center;'>🚑 Smart Triage & Hospital Dispatch</h1>
    <p style='text-align: center; color: gray;'>
        AI-assisted emergency risk assessment and hospital allocation
    </p>
    """,
    unsafe_allow_html=True
)

ask_device_location()

st.info(DISCLAIMER, icon="⚕️")

if model is None:
    st.error(
        "❌ **The AI model could not be loaded. Manual triage mode.** "
        "Red-flag symptom rules still run; otherwise a clinician sets the "
        "risk level."
    )
    st.caption(
        f"The model is downloaded from Hugging Face ({APP_MODEL}) on the first "
        "start. Check the internet connection, then retry."
    )
    st.button("🔄 Retry loading the AI model", on_click=load_model.clear)

st.divider()


# --------------------------------------------------------------------------
# Patient input
# --------------------------------------------------------------------------

if st.session_state.patient is None:

    st.subheader("🧑‍⚕️ Patient Information")

    with st.container(border=True):

        st.caption(
            "🔒 Demo only: use fictional or anonymised cases. Do not enter "
            "real patient names or identifying details."
        )

        name = st.text_input(
            "Patient name or alias (optional)",
            placeholder="Leave blank if unknown"
        )

        st.caption(location_caption() + " You can change it after the assessment.")

        symptoms = st.text_area(
            "Describe symptoms",
            placeholder=(
                "e.g. chest pain, shortness of breath, unconscious...\n"
                "Bahasa Indonesia juga didukung, mis. nyeri dada, sesak napas"
            )
        )

        if st.button("🔍 Assess Patient", width="stretch"):

            problem = input_error(symptoms)

            if problem:
                st.warning(problem)

            else:
                text = symptoms.strip()
                prediction = None
                notice = None

                if model is not None:
                    try:
                        with st.spinner("Analysing symptoms..."):
                            prediction = model.predict(text)
                    except Exception:
                        logger.exception("Triage model inference failed")
                        notice = (
                            "❌ The AI assessment failed for this patient. "
                            "Switched to manual triage."
                        )

                if prediction is None:
                    assessment = assess(text, None)
                else:
                    assessment = assess(
                        text,
                        prediction.probabilities,
                        prediction.was_truncated,
                        high_alert_threshold=model.high_alert_threshold,
                    )

                st.session_state.patient = {
                    "name": name.strip() or "Unknown patient",
                    "symptoms": text,
                }
                st.session_state.assessment = assessment

                if assessment.escalated:
                    source = SOURCE_SAFETY
                elif assessment.model_available:
                    source = SOURCE_MODEL
                else:
                    source = SOURCE_NONE
                set_risk(assessment.risk, source)
                st.session_state.notice = notice  # after set_risk, which clears it

                if assessment.model_available:
                    model_part = (
                        f"model {assessment.model_label} "
                        f"({assessment.model_confidence:.0%})"
                    )
                else:
                    model_part = "AI unavailable"
                add_log(
                    "Assessed",
                    f"{model_part} → {assessment.risk or 'manual triage'}",
                )
                st.rerun()


# --------------------------------------------------------------------------
# Triage result
# --------------------------------------------------------------------------

elif not st.session_state.dispatched:

    patient = st.session_state.patient
    a = st.session_state.assessment
    risk = st.session_state.risk
    source = st.session_state.risk_source
    hospital = get_hospital(st.session_state.hospital_id)
    review_pending = a.needs_review and source != SOURCE_CLINICIAN

    st.subheader("📋 Triage Result")

    if st.session_state.notice:
        st.error(st.session_state.notice)

    with st.container(border=True):

        st.markdown(f"Patient: **{md_escape(patient['name'])}**")

        col1, col2, col3 = st.columns(3)
        col1.metric("Final risk level", RISK_DISPLAY[risk])
        if a.model_available:
            col2.metric("AI prediction", RISK_DISPLAY[a.model_label])
            col3.metric("AI confidence", f"{a.model_confidence:.0%}")
        else:
            col2.metric("AI prediction", "Unavailable")
            col3.metric("AI confidence", "–")

        st.caption(f"Final risk level decided by: **{source}**")

        if a.model_available:
            with st.expander("Model probabilities"):
                for level in RISK_LEVELS:
                    p = a.probabilities[level]
                    st.progress(p, text=f"{level}: {p:.1%}")
                st.caption(
                    "High confidence is not a guarantee: the model can be "
                    "confidently wrong."
                )

        if source == SOURCE_SAFETY:
            for reason in a.escalation_reasons:
                st.warning(f"⬆️ Escalated to HIGH_RISK: {reason}.")
        elif a.red_flags:
            st.caption("Red-flag symptoms mentioned: " + ", ".join(a.red_flags))

        if a.caution_flags and not review_pending:
            st.caption("Warning signs mentioned: " + ", ".join(a.caution_flags))

        st.divider()

        if risk == HIGH:
            st.error("⚠️ Critical condition: immediate attention required")
        elif risk == MEDIUM:
            st.warning("⚠️ Moderate risk: prompt treatment required")
        elif risk == LOW:
            st.success("✅ Low risk: non-emergency condition")
        else:
            st.info("A clinician must set the risk level below.")

        minutes = minutes_to_hospitals()[0]
        if risk is None:
            pass
        elif hospital is None:
            st.error(
                "❌ No suitable hospital can currently take this patient."
            )
            if risk == LOW:
                st.info(
                    "Low-risk patients are not sent to class 1 hospitals. "
                    "Consider referral to primary care (Puskesmas / klinik), "
                    "or re-classify the patient if a higher level of care is "
                    "clinically needed."
                )
        else:
            st.success(
                f"🏥 Recommended hospital: "
                f"{hospital.name} ({hospital.class_label})"
            )
            specialist_note(risk, hospital, minutes)
            if is_downgrade(risk, hospital):
                st.warning(
                    "⚠️ Higher-level hospitals are full. This facility is "
                    "less capable than recommended for this risk level."
                )

        if risk is not None:
            nearest_emergency_list(hospital)

        if hospital is not None:
            st.markdown("**📍 Patient location**")
            location_controls()
            route_map(hospital, key="route_preview", clickable=True)

    # CLINICIAN REVIEW / OVERRIDE

    if review_pending:
        st.error(
            "🧑‍⚕️ **Clinician review required** before dispatch:\n"
            + "\n".join(f"- {reason}" for reason in a.review_reasons)
        )
        panel = st.container(border=True)
    else:
        panel = st.expander("🧑‍⚕️ Clinician override")

    with panel:
        reviewed_risk = st.selectbox(
            "Confirmed risk level (clinician decision)",
            RISK_LEVELS,
            index=RISK_LEVELS.index(risk) if risk else None,
            placeholder="Choose a risk level",
            format_func=lambda level: RISK_DISPLAY[level],
        )
        reason = st.text_input(
            "Reason (required when lowering the risk level)",
            key="override_reason",
        )
        button_label = (
            "✅ Confirm Risk Level" if review_pending else "✅ Apply Override"
        )
        if st.button(button_label, width="stretch"):
            lowering = (
                risk is not None
                and reviewed_risk is not None
                and SEVERITY[reviewed_risk] < SEVERITY[risk]
            )
            if reviewed_risk is None:
                st.warning("Choose a risk level first.")
            elif lowering and not reason.strip():
                st.error(
                    "Please give a reason for lowering the risk level."
                )
            else:
                detail = f"{risk or 'not set'} → {reviewed_risk}"
                if reason.strip():
                    detail += f" (reason: {reason.strip()})"
                add_log("Clinician decision", detail)
                set_risk(reviewed_risk, SOURCE_CLINICIAN)
                st.rerun()

    st.markdown("### Confirm Dispatch")

    st.text_input(
        "Operator name (optional, not verified)",
        key="operator_name",
    )
    acknowledged = st.checkbox(
        "I have reviewed this assessment and confirm the dispatch",
        key="dispatch_ack",
        disabled=review_pending or hospital is None,
    )

    col1, col2 = st.columns(2)

    with col1:
        if review_pending:
            dispatch_help = "Confirm the risk level first"
        elif hospital is None:
            dispatch_help = "No hospital available"
        elif not acknowledged:
            dispatch_help = "Tick the confirmation box first"
        else:
            dispatch_help = None

        st.button(
            "🚑 Dispatch Patient",
            width="stretch",
            disabled=dispatch_help is not None,
            help=dispatch_help,
            on_click=dispatch_patient,
        )

    with col2:
        st.button("↩️ Reassess", width="stretch", on_click=reset_patient)


# --------------------------------------------------------------------------
# Dispatch success
# --------------------------------------------------------------------------

else:

    hospital = get_hospital(st.session_state.hospital_id)

    st.success("🚑 Patient successfully dispatched")

    st.markdown(
        f"**🏥 Hospital:** {hospital.name} ({hospital.class_label})  \n"
        f"**Risk level:** {RISK_DISPLAY[st.session_state.risk]} "
        f"(decided by {st.session_state.risk_source})"
    )

    with st.container(border=True):
        route_map(hospital, key="route_dispatched", clickable=False)

    st.button("➕ New Patient", width="stretch", on_click=reset_patient)


# --------------------------------------------------------------------------
# Hospital status and session log
# --------------------------------------------------------------------------

with st.expander("🏨 Hospital Capacity Status"):

    for h in st.session_state.hospitals:
        status = (
            f"**{h.name}** ({h.class_label})\n"
            f"- Normal: {h.current}/{h.capacity}"
        )
        if h.ugd_capacity > 0:
            status += f"\n- UGD (HIGH_RISK only): {h.ugd_current}/{h.ugd_capacity}"
        st.write(status)

    st.caption(
        "⚠️ Capacity is tracked per browser session for simulation purposes "
        "and resets when the page reloads. It is not shared between users."
    )

    st.button("🔄 Reset simulation", width="stretch", on_click=reset_simulation)

with st.expander(f"📝 Session log ({len(st.session_state.log)})"):
    if st.session_state.log:
        st.dataframe(st.session_state.log, hide_index=True, width="stretch")
    else:
        st.caption("No events yet.")
