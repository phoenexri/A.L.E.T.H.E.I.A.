# ALETHEIA ("Ally")
**Always Lying Even Though Humans Expect Intelligent Actions**

A from-scratch 7-DOF robotic arm with a telescoping boom and a tentacle-style wrapping gripper. I'm designing every layer myself, from the mechanics and CAD to the PCBs, motor drivers and control software, to learn hands-on what a classroom project can't teach.

> Built by Arjun, a Purdue student working toward electrical engineering and humanoid robotics. Follow the build on Instagram: [@arjuna.mov](https://www.instagram.com/arjuna.mov)

## Goals
- Learn ECE, mechanical design and controls by building every layer myself
- Grip odd shapes with a multi-tentacle gripper instead of a standard claw
- Reach 0.5 mm repeatability on a student budget

The scope came from what fits my budget and what I find interesting: a high-precision arm with a different way of gripping objects, with accuracy improving over time.

## Specs (Target)
| Spec | Target |
|---|---|
| Degrees of freedom | 7 (base, shoulder, telescoping boom, elbow, 3-axis wrist) |
| Reach | ~3 in minimum, 2 ft maximum |
| Payload | 2 lb typical, 2.5 lb max |
| Repeatability | 0.5 mm |
| Gripper | Tentacle-style wrapping gripper |
| Budget | ~$1,100 (cap $1,300), likely to change as research continues |

## Accuracy Roadmap
1. Basic joint calibration
2. Camera-based calibration
3. Live camera correction (closed-loop vision)

## Tech Stack
- **CAD / Mechanical:** 3D-printed structure, [CAD tool]
- **Electronics:** Custom PCBs designed in EasyEDA, custom motor drivers
- **Firmware:** C
- **Software / Kinematics:** Python (inverse kinematics, calibration, vision)
