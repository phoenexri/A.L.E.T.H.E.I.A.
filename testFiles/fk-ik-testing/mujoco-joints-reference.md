# MuJoCo modeling reference: bodies, joints, geoms, actuators

Companion to `arm_4dof.py` / `arm_4dof.xml`. Defaults and units below were checked in **MuJoCo 4.1.0** (pip) on 2026-12-10. Every heading links to the official XML reference, which is the real source of truth: <https://mujoco.readthedocs.io/en/stable/XMLreference.html>.

Read alongside:
- **Modeling guide** (how to think about building a model): <https://mujoco.readthedocs.io/en/stable/modeling.html>
- **Overview / Computation** (what MuJoCo actually solves each step): <https://mujoco.readthedocs.io/en/stable/overview.html>, <https://mujoco.readthedocs.io/en/stable/computation/index.html>
- **Python bindings** (`MjModel`, `MjData`, viewer, `MjSpec`): <https://mujoco.readthedocs.io/en/stable/python.html>
- **MuJoCo Menagerie**, real robot models to read and learn from (look at `universal_robots_ur5e`, `franka_emika_panda`, `trossen_wx250s`): <https://github.com/google-deepmind/mujoco_menagerie>

---

## 1. The mental model: 5 building blocks

| Element | Plain meaning | Has physics? |
|---|---|---|
| `body` | A rigid part with its own coordinate frame. Bodies nest: a child body rides on its parent. | Mass/inertia (from its geoms or `inertial`) |
| `joint` | Declared **inside** a body, it says how that body may move relative to its **parent**. No joint = welded to the parent. | Yes |
| `geom` | A shape attached to a body: what you see, what collides, and (by default) where mass comes from. | Yes |
| `site` | A named point/frame with no physics. Use it to mark the end effector, sensor spots, targets. | No |
| `actuator` | A motor model that pushes on a joint (or tendon). Listed in a separate `<actuator>` section. | Yes |

The nesting **is** the kinematic chain: `world → base → turret → upper_arm → telescope → forearm`. Each `<body pos=... quat=...>` is that body's frame relative to its parent frame. This is exactly the chain of transforms you'll later write as 4×4 matrices / DH parameters.

`model` vs `data`: `MjModel` holds everything fixed (lengths, masses, ranges). `MjData` holds everything that changes (joint positions `qpos`, velocities `qvel`, controls `ctrl`, computed world positions `xpos`, `site_xpos`).

---

## 2. Joint types ([`joint`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint))

| Type | Motion | DOF | Numbers in `qpos` | Use on your arm |
|---|---|---|---|---|
| `hinge` (default) | Rotation about `axis` | 1 | 1 angle (rad) | Base, shoulder, elbow, wrist |
| `slide` | Translation along `axis` | 1 | 1 distance (m) | Telescope |
| `ball` | Rotation in any direction about a point | 3 | 4 (a quaternion) | Not recommended: real wrists are 3 hinges |
| `free` | Fly anywhere: 3 translate + 3 rotate | 6 | 7 (xyz + quaternion) | Objects the gripper picks up |

Notes:
- `qpos` and `qvel` can have different lengths (`nq` vs `nv`) because ball/free joints store rotation as a 4-number quaternion but have 3 rotational velocities. For your all-hinge-and-slide arm, `nq == nv`.
- Model your spherical wrist as **3 hinges with intersecting axes**, not a `ball`. Reason: a real wrist has 3 motors, each needs its own joint to attach an actuator to, and your IK/Jacobian code wants 7 scalar angles.
- Find where a joint lives: `model.joint('elbow').qposadr`, or simply `data.joint('elbow').qpos`.

### Joint attributes that matter

| Attribute | Default (4.1) | Plain meaning | Tip |
|---|---|---|---|
| `type` | `hinge` | See table above | |
| `axis` | `0 0 1` | Rotation axis (hinge) or slide direction (slide), in the **body's** frame. Normalized automatically. | Right-hand rule decides which way is positive. On the demo, shoulder uses `0 -1 0` so positive = arm lifts. |
| `pos` | `0 0 0` | Where the joint pivot sits, in the body frame. | Easiest habit: put the body origin AT the joint, leave `pos` at 0. |
| `range` | `0 0` | Min/max position. Degrees for hinges (if `compiler angle="degree"`, the default), meters for slides. | |
| `limited` | `auto` | Whether `range` is enforced. With `autolimits="true"` (default), giving a range turns limits on. | |
| `damping` | 0 | Force opposing velocity: torque = −damping × ω. Like moving through oil. | Small values (0.1–1) make sims stable and less twitchy. |
| `armature` | 0 | Extra inertia added to the joint. Models a motor's rotor seen through a gearbox (rotor inertia × gear ratio²). | Matters a lot for geared motors. Your cycloidal drives will have a big one. |
| `frictionloss` | 0 | Constant friction torque (dry friction / stiction in the gearbox). | Add later to see how friction hurts precision. |
| `stiffness` | 0 | Spring pulling the joint toward `springref`. | Exactly how you'd model your **shoulder counterbalance spring**. |
| `springref` | 0 | Joint position where that spring is relaxed. | |
| `ref` | 0 | Joint position in the "as drawn" XML pose. Rarely needed; leave 0. | |
| `actuatorfrcrange` | none | Caps total actuator force on this joint. | Use to model motor torque limits. |

[armature](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint-armature) · [frictionloss](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint-frictionloss) · [stiffness](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint-stiffness) · [springref](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint-springref) · [ref](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint-ref) · [actuatorfrcrange](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint-actuatorfrcrange)

---

## 3. Modeling the telescope (slide joint)

The pattern used in the demo:

```xml
<body name="upper_arm">                 <!-- outer tube, rotates at shoulder -->
  <joint name="shoulder" type="hinge" axis="0 -1 0"/>
  <geom type="capsule" fromto="0 0 0  0.25 0 0" size="0.02"/>
  <body name="telescope">               <!-- inner tube -->
    <joint name="telescope" type="slide" axis="1 0 0" range="0 0.10"/>
    <geom type="capsule" fromto="0.10 0 0  0.25 0 0" size="0.014"/>
    <body name="forearm" pos="0.25 0 0"> <!-- elbow at end of inner tube -->
      <joint name="elbow" type="hinge" axis="0 -1 0"/>
      ...
```

Key idea: the slide axis is **along the upper arm** (`1 0 0` in the upper-arm frame), so it stays aligned with the arm whatever the shoulder angle. Effective upper-arm length = `L1 + q_telescope`. In your FK that's just a variable link length; in DH terms it's a **prismatic joint** (d is the variable instead of θ).

Ways to model it, with tradeoffs:

| Option | How | Pros | Cons |
|---|---|---|---|
| **A. Ideal slide joint** (recommended now) | One `slide` joint + position actuator, like the demo | Simple, maps 1:1 to your kinematics | Ignores how it's driven |
| B. Slide + gear on a motor | `motor`/`position` actuator with `gear` = lead-screw ratio (e.g. rad→m), or drive a hinge "motor" joint and couple it with an `equality joint` constraint | Models the real lead screw/belt ratio and motor torque | More parameters to get right |
| C. Slide + tendon | Pulley/cable through `tendon` elements | Matches a cable-driven design | Overkill until you've picked the mechanism |

Recommendation: stay on A through all of Phase 0 (FK/IK). Move to B once you've chosen the telescope drive (lead screw vs belt) in Phase 1, so the sim tells you the motor torque you'd need.

Watch out: a slide joint's actuator force is in **newtons** and gains are per **meter**, so its `kp` needs to be much larger than a hinge's (demo: 2000 vs 200).

---

## 4. Body & geom attributes

### [`body`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body)
| Attribute | Meaning |
|---|---|
| `name` | Use names everywhere; you look things up by them (`data.body('forearm').xpos`). |
| `pos` | Body frame origin relative to the parent frame. **This is where link lengths go**: a child at `pos="L1 0 0"` sits L1 along the parent's x. |
| `quat` / `euler` / `axisangle` / `xyaxes` / `zaxis` | Orientation relative to the parent (pick one). `quat` is `w x y z`. `euler` is easiest to read; uses `compiler eulerseq` (default `xyz`). |

### [`geom`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom)
| Attribute | Default | Meaning |
|---|---|---|
| `type` | `sphere` | `plane, sphere, capsule, ellipsoid, cylinder, box, mesh` (mesh = your CAD STL later). |
| `size` | | Depends on type: sphere `r`; capsule/cylinder `r halflength`; box `hx hy hz` (**half** sizes). |
| [`fromto`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom-fromto) | | For capsule/cylinder/box: give two endpoints `x1 y1 z1 x2 y2 z2` and only the radius in `size`. Easiest way to draw a link from joint to joint. |
| `pos`, `quat` | 0 / identity | Shape placement within its body (when not using `fromto`). |
| `mass` | | Total mass of this geom. If given, overrides density. |
| `density` | 1000 (water) | kg/m³, used when `mass` isn't given. A printed PLA part is ~1240 at 100% infill, much less with sparse infill. |
| `rgba` | | Color + transparency. |
| `contype`, `conaffinity` | 1, 1 | Collision bit masks. Two geoms collide if `(contype1 & conaffinity2) or (contype2 & conaffinity1)`. Set both 0 to disable. Parent/child bodies never collide with each other by default. |
| `friction` | `1 0.005 0.0001` | Sliding, torsional, rolling friction. Matters for the gripper later. |

### [`inertial`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-inertial) (optional)
Put `<inertial pos=... mass=... diaginertia=.../>` in a body to override what the geoms imply. Use it once your CAD tool gives you real mass and inertia for each printed link. Until then, geom `mass` is fine.

### [`site`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-site)
`<site name="ee" pos="L2 0 0"/>`. Read with `data.site('ee').xpos` (position) and `data.site('ee').xmat` (3×3 rotation, flattened). This is the number to check your FK against.

---

## 5. Actuators ([`actuator`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator))

All actuators boil down to: **force = gain × ctrl + bias**, then multiplied by `gear` onto the joint. The shortcuts:

| Type | What `ctrl` means | Force law | Default gain (4.1) | Real-world analog | When to use |
|---|---|---|---|---|---|
| [`motor`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-motor) | Torque (N·m) or force (N) | `gear × ctrl` | gear 1 | Motor driver in torque/current mode (your FOC board) | When **you** write the controller (PID, computed torque) |
| [`position`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-position) | Target position | `kp(ctrl − q) − kv·q̇` | kp 1, kv 0 | Hobby servo / stepper in position mode | FK/IK work: just send angles (recommended for Phase 0) |
| [`velocity`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-velocity) | Target velocity | `kv(ctrl − q̇)` | kv 1 | Driver in velocity mode | Jogging, velocity-based IK |
| [`intvelocity`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-intvelocity) | Target velocity, integrated into a position target | position servo on ∫ctrl | | Stepper fed step rate | Smooth velocity control without drift |
| [`general`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-general) | Anything | You set `gainprm`/`biasprm`/`dyntype` | | Anything, incl. motor time constant | When the shortcuts aren't enough |

Common attributes:
| Attribute | Meaning |
|---|---|
| `joint` | Which joint it drives (or `tendon`, `site`). |
| `kp` | Position gain: stiffness of the "virtual spring" to the target. Bigger = tighter tracking, more prone to shaking. |
| [`kv`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-position-kv) | Velocity gain (damping) on `position`. Stops overshoot. |
| [`dampratio`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-position-dampratio) | Alternative to `kv`: 1 = critically damped (fastest without overshoot). MuJoCo computes kv for you. |
| `ctrlrange` | Allowed range of `ctrl`. Values outside get clipped. |
| `ctrllimited` | `auto` by default: on if `ctrlrange` given. |
| `forcerange` / `forcelimited` | Cap on output force: models motor torque limits. **Add this** when you know your motors; it shows whether the arm can actually hold 2 lb. |
| `gear` | Multiplier from actuator to joint. With a `motor`, set it to your gearbox ratio and `ctrl` becomes motor-side torque. |

**Steady-state sag:** a position actuator holding against gravity needs some error to make torque (`torque = kp × error`). In the demo the shoulder sits ~0.3° low under gravity. Raising kp shrinks it; a real controller adds an integral term or gravity compensation. Good thing to plot.

---

## 6. Units gotchas (checked in 4.1)

- `compiler angle="degree"` (the default) converts joint `range`, `ref`, `springref`, and `euler` from degrees. It does **not** convert actuator `ctrlrange`, and `data.qpos` / `data.ctrl` are **always radians**. The demo writes ctrlrange in radians for that reason.
- `fromto`, `pos`, `size`: meters. Masses: kg. Forces: N, torques: N·m.
- `quat` order is `w x y z` (scalar first). SciPy uses `x y z w`. Easy bug.
- Box `size` is half-lengths; capsule/cylinder second size number is half-length.

---

## 7. Global setup elements

| Element | What to know |
|---|---|
| [`compiler`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#compiler) | `angle` (degree/radian), [`autolimits`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#compiler-autolimits), `meshdir` for CAD meshes later. |
| [`option`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#option) | `timestep` (default 0.002 s), `gravity`, `integrator` (`implicitfast` is stable with damping; recommended for robots). |
| [`default`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#default) | Set attributes once for every joint/geom/etc. Named classes let you have e.g. a "big_joint" and "wrist_joint" style. |
| [`sensor`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#sensor) | `jointpos` (= encoder), `framepos` (site position), `jointactuatorfrc`, `accelerometer`, etc. Results go in `data.sensordata`. Add `noise` to simulate real encoders. |
| [`equality`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality) | Constraints between parts: couple two joints, weld, connect. Useful for gear coupling and closed loops. |
| [`tendon`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#tendon) | Cables over pulleys/sites. This is how you'll simulate the tendon-driven tentacle gripper. |

---

## 8. Keeping link lengths as parameters: options

MJCF has no variables, so you need a way to keep each length in one place.

| Option | How | Pros | Cons |
|---|---|---|---|
| **A. Python f-string template** (demo) | `PARAMS` dict → XML string | Dead simple, the XML stays readable, easy to sweep lengths in a loop | String formatting can hide typos; no checking until compile |
| B. `MjSpec` API | Build/edit the model as Python objects (`mujoco.MjSpec`), then `spec.compile()` | Official, structured, can edit a loaded XML (e.g. `spec.body('forearm').pos = ...`) | Newer API, more to learn up front |
| C. Hand-written static XML | Type numbers directly | Zero tooling | Changing a length means editing 3+ places; easy to get out of sync |

Recommendation: **A for now** (what you have). Try **B** when you build the 7-DOF model, because looping to add 3 wrist joints is cleaner with objects than strings. Docs: <https://mujoco.readthedocs.io/en/stable/programming/modeledit.html>.

---

## 9. Suggested exercises (in order)

1. Run `python arm_4dof.py`, drag the joint sliders in the viewer's right panel (Control section), and watch which way each joint moves. Predict before you drag.
2. Fill in `my_forward_kinematics()` in the script. The script prints your error vs MuJoCo every half second. Target: < 0.001 mm.
3. Change `telescope_travel` and `forearm_length`, rerun, and confirm your FK still matches without edits (it should, if it reads `PARAMS`).
4. Write analytic IK: given an (x, y, z) target, get base_yaw from `atan2(y, x)`, then it's your 2-link planar IK with one extra choice (telescope length). Notice that with 4 joints and only 3 position numbers to hit, there are **infinitely many** solutions: that's redundancy, the same thing your 7-DOF arm has. Pick a rule (e.g. "telescope half extended") and see how it behaves.
5. Add `forcerange` to the shoulder and hang a 1 kg sphere at `ee` (a body with a geom, no joint). Find the smallest torque that still holds the pose. This is the start of motor sizing.
6. Add a 3-hinge wrist (yaw, pitch, roll with intersecting axes) to get to your 7 DOF.
