"""
4-DOF arm in MuJoCo: base swivel, shoulder, telescope, elbow.

This is the first four joints of your 7-DOF "Option A" layout (the 3-joint
wrist is left off), so it teaches both joint types you need:
  - hinge joints (rotate about an axis):    base_yaw, shoulder, elbow
  - a slide joint (move along an axis):     telescope

How to run:
  pip install mujoco numpy
  python arm_4dof.py                 # opens the interactive viewer
  python arm_4dof.py --headless      # no window, just prints numbers
  python arm_4dof.py --write-only    # only writes arm_4dof.xml and exits

Why the XML is generated from Python:
  MJCF (MuJoCo's XML format) has no variables, so a link length typed into
  the XML has to be repeated in every place that depends on it (geom end,
  child body position, site position). Building the XML from the PARAMS
  dict below keeps each length in ONE place. The generated arm_4dof.xml is
  also written next to this script so you can read it or open it directly
  with:  python -m mujoco.viewer --mjcf=arm_4dof.xml

Conventions (match your 2-link planar FK):
  - Units: meters, kilograms, seconds. Angles in the XML are degrees
    (MJCF default); MuJoCo reports joint angles in RADIANS in data.qpos.
  - World frame: +x forward, +y left, +z up.
  - All joints at 0 = arm points straight forward along +x, horizontal.
  - Shoulder and elbow use axis (0, -1, 0) so a POSITIVE angle lifts the
    arm UP (right-hand rule: rotating about +y would tip +x DOWN toward -z).
  - Elbow angle is RELATIVE to the upper arm, like your theta2.
"""

import argparse
import math
import os
import sys
import time

import mujoco
import numpy as np

# ---------------------------------------------------------------------------
# 1. Parameters: change these, rerun, and the model updates everywhere.
# ---------------------------------------------------------------------------
PARAMS = {
    # Geometry (meters)
    "base_height":      0.10,   # floor to shoulder axis
    "base_radius":      0.06,
    "upper_arm_length": 0.25,   # shoulder axis to elbow axis, telescope retracted
    "telescope_travel": 0.10,   # how far the telescope can extend
    "forearm_length":   0.25,   # elbow axis to end-effector point
    "link_radius":      0.02,   # visual/collision thickness of the links

    # Masses (kg). Set explicitly so they don't depend on geom size * density.
    "base_mass":      1.0,
    "upper_arm_mass": 0.30,
    "telescope_mass": 0.15,
    "forearm_mass":   0.25,

    # Joint ranges (degrees for hinges, meters for the slide)
    "base_yaw_range": (-180, 180),
    "shoulder_range": (-30, 120),
    "elbow_range":    (-150, 150),

    # Joint "feel"
    "damping":  0.5,    # resists velocity (like moving through thick oil)
    "armature": 0.01,   # extra rotor inertia felt through a gearbox

    # Position-actuator gains (a built-in PD controller per joint)
    "kp_hinge": 200.0,  # N*m per rad of error
    "kv_hinge": 5.0,    # N*m per rad/s
    "kp_slide": 2000.0, # N per m of error
    "kv_slide": 50.0,   # N per m/s
}

HERE = os.path.dirname(os.path.abspath(__file__))
XML_PATH = os.path.join(HERE, "arm_4dof.xml")


# ---------------------------------------------------------------------------
# 2. Build the MJCF text from PARAMS.
# ---------------------------------------------------------------------------
def build_mjcf(p: dict) -> str:
    """Return the MJCF XML string for the arm described by p."""
    L1 = p["upper_arm_length"]
    L2 = p["forearm_length"]
    r = p["link_radius"]
    s_max = p["telescope_travel"]
    # Inner tube sits inside the outer tube; its far end is the elbow axis.
    inner_start = 0.4 * L1

    return f"""<mujoco model="arm_4dof">
  <!-- angle="degree" is the default; written out so it's obvious.
       Everything else is SI units. -->
  <compiler angle="degree" autolimits="true"/>

  <!-- timestep: 2 ms physics step. gravity is on by default (0 0 -9.81). -->
  <option timestep="0.002" integrator="implicitfast"/>

  <default>
    <!-- Defaults apply to every element of that type unless overridden.
         contype/conaffinity = 0 turns collisions OFF for arm parts, so the
         links can pass through each other and the floor. For FK/IK work that
         keeps things simple; turn it on later when you care about contact. -->
    <geom contype="0" conaffinity="0" rgba="0.75 0.75 0.8 1"/>
    <joint damping="{p['damping']}" armature="{p['armature']}"/>
    <site size="0.012" rgba="1 0.2 0.2 1"/>
  </default>

  <visual>
    <global offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.2 0.25 0.3" rgb2="0.15 0.18 0.22"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>
  </asset>

  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="1 1 0.05" material="grid"/>

    <!-- ===== Base (fixed to the world: no joint) ===== -->
    <body name="base" pos="0 0 0">
      <geom type="cylinder" size="{p['base_radius']} {p['base_height']/2}"
            pos="0 0 {p['base_height']/2}" mass="{p['base_mass']}"
            rgba="0.3 0.3 0.35 1"/>

      <!-- ===== Turret: spins about vertical z (joint 1, base_yaw) ===== -->
      <body name="turret" pos="0 0 {p['base_height']}">
        <joint name="base_yaw" type="hinge" axis="0 0 1"
               range="{p['base_yaw_range'][0]} {p['base_yaw_range'][1]}"/>
        <geom type="sphere" size="{r*1.6}" mass="0.05" rgba="0.3 0.3 0.35 1"/>

        <!-- ===== Upper arm (outer tube): pitches up/down (joint 2) ===== -->
        <!-- Body frame origin = shoulder axis. Link drawn along +x. -->
        <body name="upper_arm" pos="0 0 0">
          <joint name="shoulder" type="hinge" axis="0 -1 0"
                 range="{p['shoulder_range'][0]} {p['shoulder_range'][1]}"/>
          <geom name="upper_arm_geom" type="capsule" size="{r}"
                fromto="0 0 0  {L1} 0 0" mass="{p['upper_arm_mass']}"/>

          <!-- ===== Telescope (inner tube): slides along +x (joint 3) ===== -->
          <!-- A slide joint moves the body (and everything below it) along
               its axis. At qpos=0 it is fully retracted; at qpos=travel it is
               fully extended. -->
          <body name="telescope" pos="0 0 0">
            <joint name="telescope" type="slide" axis="1 0 0"
                   range="0 {s_max}" damping="{p['damping']*10}"/>
            <geom name="telescope_geom" type="capsule" size="{r*0.7}"
                  fromto="{inner_start} 0 0  {L1} 0 0"
                  mass="{p['telescope_mass']}" rgba="0.9 0.6 0.2 1"/>

            <!-- ===== Forearm: elbow pitch (joint 4) ===== -->
            <!-- Elbow axis sits at the END of the inner tube, so extending
                 the telescope pushes the elbow outward. -->
            <body name="forearm" pos="{L1} 0 0">
              <joint name="elbow" type="hinge" axis="0 -1 0"
                     range="{p['elbow_range'][0]} {p['elbow_range'][1]}"/>
              <geom name="forearm_geom" type="capsule" size="{r*0.9}"
                    fromto="0 0 0  {L2} 0 0" mass="{p['forearm_mass']}"
                    rgba="0.4 0.6 0.9 1"/>

              <!-- Site = a named point with no physics. Read its world
                   position with data.site('ee').xpos -->
              <site name="ee" pos="{L2} 0 0"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <!-- position actuator = built-in PD servo:
           force = kp * (ctrl - qpos) - kv * qvel
         ctrl is the TARGET joint position, in RADIANS for hinges.
         Units gotcha: compiler angle="degree" converts joint range, but
         NOT actuator ctrlrange (checked in MuJoCo 4.1). So ctrlrange is
         written in radians here. -->
    <position name="base_yaw_servo" joint="base_yaw"
              kp="{p['kp_hinge']}" kv="{p['kv_hinge']}"
              ctrlrange="{math.radians(p['base_yaw_range'][0]):.4f} {math.radians(p['base_yaw_range'][1]):.4f}"/>
    <position name="shoulder_servo" joint="shoulder"
              kp="{p['kp_hinge']}" kv="{p['kv_hinge']}"
              ctrlrange="{math.radians(p['shoulder_range'][0]):.4f} {math.radians(p['shoulder_range'][1]):.4f}"/>
    <position name="telescope_servo" joint="telescope"
              kp="{p['kp_slide']}" kv="{p['kv_slide']}"
              ctrlrange="0 {s_max}"/>
    <position name="elbow_servo" joint="elbow"
              kp="{p['kp_hinge']}" kv="{p['kv_hinge']}"
              ctrlrange="{math.radians(p['elbow_range'][0]):.4f} {math.radians(p['elbow_range'][1]):.4f}"/>
  </actuator>

  <sensor>
    <!-- Sensors are optional (you can read data.qpos directly), but they
         show up in data.sensordata and are how you'd model real encoders. -->
    <jointpos name="base_yaw_pos"  joint="base_yaw"/>
    <jointpos name="shoulder_pos"  joint="shoulder"/>
    <jointpos name="telescope_pos" joint="telescope"/>
    <jointpos name="elbow_pos"     joint="elbow"/>
    <framepos name="ee_pos" objtype="site" objname="ee"/>
  </sensor>
</mujoco>
"""


# ---------------------------------------------------------------------------
# 3. Helpers
# ---------------------------------------------------------------------------
JOINT_TYPE_NAMES = {
    mujoco.mjtJoint.mjJNT_FREE: "free",
    mujoco.mjtJoint.mjJNT_BALL: "ball",
    mujoco.mjtJoint.mjJNT_SLIDE: "slide",
    mujoco.mjtJoint.mjJNT_HINGE: "hinge",
}


def print_model_summary(model: mujoco.MjModel) -> None:
    """List every joint: type, where its value lives in qpos, and its range."""
    print(f"nq (position coords) = {model.nq}, nv (velocity coords) = {model.nv}, "
          f"nu (actuators) = {model.nu}")
    print(f"{'joint':<10} {'type':<6} {'qpos idx':<9} range")
    for j in range(model.njnt):
        jnt = model.joint(j)
        jtype = JOINT_TYPE_NAMES[int(jnt.type[0])]
        lo, hi = jnt.range
        if jtype == "hinge":
            rng = f"[{math.degrees(lo):7.1f}, {math.degrees(hi):7.1f}] deg"
        else:
            rng = f"[{lo:7.3f}, {hi:7.3f}] m"
        print(f"{jnt.name:<10} {jtype:<6} {int(jnt.qposadr[0]):<9} {rng}")
    print()


def target_trajectory(t: float, p: dict) -> np.ndarray:
    """
    Smooth demo motion: each joint follows a slow sine wave inside its range.
    Returns targets in the actuator's units: [rad, rad, m, rad].
    Replace this with your own IK output later.
    """
    return np.array([
        math.radians(60) * math.sin(0.4 * t),                     # base_yaw
        math.radians(45) + math.radians(30) * math.sin(0.6 * t),  # shoulder
        0.5 * p["telescope_travel"] * (1 - math.cos(0.5 * t)),    # telescope
        math.radians(-60) + math.radians(40) * math.sin(0.8 * t), # elbow
    ])


def my_forward_kinematics(q: np.ndarray, p: dict):
    """
    EXERCISE: write your own FK here and return the end-effector [x, y, z]
    in the world frame. q = [base_yaw, shoulder, telescope, elbow].

    Hint: solve it in the arm's vertical plane first (that's your 2-link FK
    with link 1 length = upper_arm_length + telescope), giving a horizontal
    distance r and a height z. Then rotate r about z by base_yaw, and add
    base_height to z.

    Return None until you've written it; the script then skips the check.
    """
    base_yaw = q[0]
    shoulder = q[1]
    telescope = q[2]
    elbow = q[3]
    L1 = p["upper_arm_length"]
    L2 = p["forearm_length"]
    h  = p["base_height"]
        
    # Okay so i used spherical coordinations but then i ended up using
    # cofunction identities so it would convert from sin(phi) to cos(phi)
    # so i wouldn't have to use conditional logic to determine the angle.


    x = (L1 + telescope) * math.cos(shoulder) * math.cos(base_yaw) + L2 * math.cos(elbow + shoulder) * math.cos(base_yaw)
    y = (L1 + telescope) * math.cos(shoulder) * math.sin(base_yaw) + L2 * math.cos(elbow + shoulder) * math.sin(base_yaw)
    z = h + (L1 + telescope) * math.sin(shoulder) + L2 * math.sin(elbow + shoulder)

    return np.array([x, y, z])


def report(model, data, p) -> None:
    # mj_step computes positions (xpos) BEFORE it advances qpos, so right after
    # a step, data.site(...).xpos is one step behind data.qpos. mj_forward
    # recomputes positions from the current qpos so the two match.
    mujoco.mj_forward(model, data)
    q = data.qpos.copy()
    ee = data.site("ee").xpos.copy()
    print(f"t={data.time:6.2f}s  "
          f"yaw={math.degrees(q[0]):7.2f}deg  sh={math.degrees(q[1]):7.2f}deg  "
          f"tel={q[2]*1000:6.1f}mm  elb={math.degrees(q[3]):7.2f}deg  |  "
          f"ee=({ee[0]:+.4f}, {ee[1]:+.4f}, {ee[2]:+.4f}) m")
    mine = my_forward_kinematics(q, p)
    if mine is not None:
        err_mm = np.linalg.norm(np.asarray(mine) - ee) * 1000
        print(f"           your FK error = {err_mm:.4f} mm")


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="4-DOF MuJoCo arm demo")
    ap.add_argument("--headless", action="store_true", help="no viewer window")
    ap.add_argument("--seconds", type=float, default=10.0,
                    help="sim time to run in headless mode (default 10)")
    ap.add_argument("--print-every", type=float, default=0.5,
                    help="seconds of sim time between printouts (default 0.5)")
    ap.add_argument("--write-only", action="store_true",
                    help="write arm_4dof.xml and exit")
    args = ap.parse_args()

    xml = build_mjcf(PARAMS)
    with open(XML_PATH, "w") as f:
        f.write(xml)
    print(f"Wrote {XML_PATH}")
    if args.write_only:
        return 0

    try:
        model = mujoco.MjModel.from_xml_string(xml)
    except ValueError as e:  # MuJoCo reports XML/compile errors as ValueError
        print(f"Model failed to compile:\n{e}", file=sys.stderr)
        return 1
    data = mujoco.MjData(model)
    print_model_summary(model)

    # Sanity check at the zero pose: arm straight out along +x.
    mujoco.mj_forward(model, data)  # computes positions without stepping time
    reach = PARAMS["upper_arm_length"] + PARAMS["forearm_length"]
    print(f"Zero pose ee = {data.site('ee').xpos}, expected "
          f"({reach:.3f}, 0, {PARAMS['base_height']:.3f})\n")

    steps_per_print = max(1, round(args.print_every / model.opt.timestep))

    if args.headless:
        n_steps = int(args.seconds / model.opt.timestep)
        for i in range(n_steps):
            data.ctrl[:] = target_trajectory(data.time, PARAMS)
            mujoco.mj_step(model, data)
            if i % steps_per_print == 0:
                report(model, data, PARAMS)
        return 0

    import mujoco.viewer as mj_viewer  # imported here so headless runs need no display
    # launch_passive: YOUR loop steps the physics; the viewer just draws it.
    # (On macOS, run with `mjpython arm_4dof.py` instead of `python`.)
    with mj_viewer.launch_passive(model, data) as viewer:
        i = 0
        while viewer.is_running():
            step_start = time.time()
            data.ctrl[:] = target_trajectory(data.time, PARAMS)
            mujoco.mj_step(model, data)
            if i % steps_per_print == 0:
                report(model, data, PARAMS)
            viewer.sync()
            i += 1
            # Sleep so sim time roughly matches wall-clock time.
            dt = model.opt.timestep - (time.time() - step_start)
            if dt > 0:
                time.sleep(dt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
