import matplotlib.pyplot as plt
import numpy as np
SHOW_PLOTS = True # set True while working; leave False for PyAutoGrader

''' There will be 5 model assumptions to check. Each assumption will be checked in a separate function.'''

def validate_route(waypoints):
    waypoints = np.asarray(waypoints, dtype = float)
    if waypoints.shape[0] < 2:
        raise ValueError("Waypoints must contain at least 2 points")
    elif waypoints.ndim != 2:
        raise ValueError("Waypoints must be a 2D array")
    elif waypoints.shape[1] != 2:
        raise ValueError("Waypoints must have exactly 2 columns")
    elif not np.all(np.isfinite(waypoints)):
        raise ValueError("Waypoints must contain only finite values")
    elif np.any(np.linalg.norm(np.diff(waypoints, axis=0), axis=1) == 0):
        raise ValueError("Waypoints must not contain duplicate points")
    return waypoints.copy()

def route_segments(waypoints):
    route = validate_route(waypoints)
    vectors = np.diff(route, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    directions = vectors/lengths[:, None]

    return {"vectors": vectors, "lengths": lengths, "directions": directions}

def track_ground_speeds(directions, airspeed, wind):
    directions = np.asarray(directions, dtype=float)

    if not np.isfinite(airspeed) or airspeed <= 0:
        raise ValueError("Airspeed must be positive and finite")
    if directions.ndim != 2 or directions.shape[1] != 2:
        raise ValueError("Directions must be a 2D array with 2 columns")
    wind = np.asarray(wind, dtype=float)
    if wind.shape != (2,):
        raise ValueError("Wind must be a 1D array of length 2")
    if not np.all(np.isfinite(wind)):
        raise ValueError("Wind must contain only finite values")
    if not np.all(np.isfinite(directions)):
        raise ValueError("Directions must contain only finite values")

    norms = np.linalg.norm(directions, axis=1)
    if not np.allclose(norms, 1.0):
        raise ValueError("Directions must be unit vectors")
    
    wind_parallel = np.dot(directions, wind)
    wind_perpendicular = np.sqrt(np.dot(wind, wind) - wind_parallel**2)

    if np.any(wind_perpendicular >= airspeed):
        raise ValueError("Track cannot be flown")
    
    ground_speeds = wind_parallel + np.sqrt(airspeed**2 - wind_perpendicular**2)

    if np.any(ground_speeds <= 0):
        raise ValueError("Track cannot be flown")
    
    return ground_speeds

def segment_flight_times(lengths, ground_speeds):
    lengths = np.asarray(lengths, dtype=float)
    ground_speeds = np.asarray(ground_speeds, dtype=float)

    if lengths.size == 0:
        raise ValueError("Arrays cannot be empty")
    if lengths.shape != ground_speeds.shape:
        raise ValueError("Shape mismatch")
    if np.any(~np.isfinite(lengths)) or np.any(~np.isfinite(ground_speeds)):
        raise ValueError("Lengths and speedsmust be finite")
    if not np.all(ground_speeds > 0):
        raise ValueError("Ground speeds must be positive")
    if not np.all(lengths > 0):
        raise ValueError("Segment lengths must be positive")
    if lengths.ndim != 1 or ground_speeds.ndim != 1:
        raise ValueError("Inputs must be 1D")
    
    return lengths / ground_speeds

def power_required(airspeed, payload_mass, p_hover=180.0, c_drag=0.08, c_payload=12.0):
    airspeed = np.asarray(airspeed, dtype=float)
    payload_mass = np.asarray(payload_mass, dtype=float)

    if airspeed.shape != payload_mass.shape:
        raise ValueError("Shape mismatch")
    if not np.all(np.isfinite(airspeed)) or not np.all(np.isfinite(payload_mass)) or not np.isfinite(p_hover) or not np.isfinite(c_drag) or not np.isfinite(c_payload):
        raise ValueError("Inputs must contain only finite values")
    if not np.all(airspeed > 0):
        raise ValueError("Airspeed must be positive")
    if not np.all(payload_mass >= 0):
        raise ValueError("Payload mass must be non-negative")
    if p_hover <= 0 or c_drag <= 0 or c_payload <= 0:
        raise ValueError("Coefficients must be positive")

    return p_hover + c_drag * airspeed**3 + c_payload * payload_mass

def battery_profile(segment_times, power_w, capacity_wh, initial_charge=100.0):

    segment_times = np.asarray(segment_times, dtype=float)

    if segment_times.ndim != 1:
        raise ValueError("segment_times must be 1D")
    if segment_times.size == 0:
        raise ValueError("segment_times cannot be empty")
    if not np.all(np.isfinite(segment_times)):
        raise ValueError("segment_times must be finite")
    if np.any(segment_times <= 0):
        raise ValueError("segment_times must be positive")
    if not np.isfinite(capacity_wh) or capacity_wh <= 0:
        raise ValueError("capacity_wh must be positive")
    if (not np.isfinite(initial_charge) or initial_charge <= 0 or initial_charge > 100):
        raise ValueError("invalid initial_charge")
    if np.ndim(power_w) == 0:
        if not np.isfinite(power_w) or power_w <= 0:
            raise ValueError("power_w must be positive")
        power = np.full_like(segment_times, power_w)
    else:
        power = np.asarray(power_w, dtype=float)
        if power.shape != segment_times.shape:
            raise ValueError("Shape mismatch")
        if not np.all(np.isfinite(power)):
            raise ValueError("power_w must be finite")
        if np.any(power <= 0):
            raise ValueError("power_w must be positive")

    segment_energy_wh = power * segment_times / 3600.0
    cumulative_energy_wh = np.concatenate(([0.0], np.cumsum(segment_energy_wh)))
    charge_percent = (initial_charge - 100.0 * cumulative_energy_wh / capacity_wh)

    return {"segment_energy_wh": segment_energy_wh,"cumulative_energy_wh": cumulative_energy_wh,"charge_percent": charge_percent}

def minimum_capacity_wh(total_energy_wh, initial_charge=100.0, reserve_charge=20.0):
    if not np.isfinite(total_energy_wh):
        raise ValueError("Energy must be finite")
    if total_energy_wh <= 0:
        raise ValueError("Energy must be positive")
    if not (0 <= reserve_charge < initial_charge <= 100):
        raise ValueError("Invalid charge values")

    return float(100 * total_energy_wh /(initial_charge - reserve_charge))

def simulate_delivery(
    waypoints,
    airspeed,
    wind,
    payload_mass,
    battery_capacity_wh,
    initial_charge=100.0,
    reserve_charge=20.0,
    p_hover=180.0,
    c_drag=0.08,
    c_payload=12.0,
    ):
    route = route_segments(waypoints)

    distances = route["lengths"]

    ground_speeds = track_ground_speeds(route["directions"],airspeed,wind)

    times = segment_flight_times(distances,ground_speeds)

    power = power_required(airspeed,payload_mass,p_hover,c_drag,c_payload)

    battery = battery_profile(times,power,battery_capacity_wh,initial_charge)

    cumulative_time = np.concatenate(([0.0], np.cumsum(times)))

    total_distance = float(np.sum(distances))
    total_time = float(np.sum(times))
    total_energy_wh = float(battery["cumulative_energy_wh"][-1])

    final_charge = float(battery["charge_percent"][-1])

    min_capacity = minimum_capacity_wh(total_energy_wh,initial_charge,reserve_charge)

    can_complete = bool(final_charge >= reserve_charge)

    return {
        "distances": distances,
        "ground_speeds": ground_speeds,
        "times": times,
        "cumulative_time": cumulative_time,
        "segment_energy_wh": battery["segment_energy_wh"],
        "cumulative_energy_wh": battery["cumulative_energy_wh"],
        "charge_percent": battery["charge_percent"],
        "total_distance": total_distance,
        "total_time": total_time,
        "total_energy_wh": total_energy_wh,
        "final_charge": final_charge,
        "minimum_capacity_wh": min_capacity,
        "reserve_charge": float(reserve_charge),
        "can_complete": can_complete,
    }

DEMO_WAYPOINTS = np.array(
[
[0.0, 0.0],
[1200.0, 200.0],
[2200.0, 900.0],
[3400.0, 900.0],
[4200.0, 200.0],
]
)
DEMO_RESULT = simulate_delivery(
DEMO_WAYPOINTS,
airspeed=12.0,
wind=np.array([2.0, -1.0]),
payload_mass=1.5,
battery_capacity_wh=160.0,
initial_charge=92.0,
reserve_charge=20.0,
)

def plot_delivery(waypoints, result):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(waypoints[:, 0],waypoints[:, 1],marker="o")

    for i, (x, y) in enumerate(waypoints):
        axes[0].text(x, y, str(i))

    axes[0].set_title("Delivery route")
    axes[0].set_xlabel("east (m)")
    axes[0].set_ylabel("north (m)")
    axes[0].set_aspect("equal")
    axes[0].grid(True)

    axes[1].plot(result["cumulative_time"] / 60,result["charge_percent"],label="charge")

    axes[1].axhline(result["reserve_charge"],color="red",linestyle="--",label="reserve")

    axes[1].set_title("Battery reserve")
    axes[1].set_xlabel("time (min)")
    axes[1].set_ylabel("charge (%)")
    axes[1].legend()
    axes[1].grid(True)

    segments = np.arange(1,len(result["ground_speeds"]) + 1)

    axes[2].bar(segments,result["ground_speeds"])

    axes[2].set_title("Segment ground speeds")
    axes[2].set_xlabel("segment")
    axes[2].set_ylabel("ground speed (m/s)")
    axes[2].grid(True)

    fig.tight_layout()

    return fig, np.asarray(axes) 

DEMO_FIGURE, DEMO_AXES = plot_delivery(DEMO_WAYPOINTS, DEMO_RESULT)
if SHOW_PLOTS:
    plt.show()