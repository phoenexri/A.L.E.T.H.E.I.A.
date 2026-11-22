# P.Y.R.O.: Precision Yield Robotic Operator

A From-Scratch 7-DOF Robotic Arm.
A long-term build of a 7-degree-of-freedom robotic arm with a telescoping boom and a tentacle-style wrapping gripper. I'm designing everything myself, from the mechanics and CAD to the PCBs, motor drivers and control software due to the technical failures of Purdue's FYE program.

> Built by Arjun, a Purdue student working toward electrical engineering and humanoid robotics. Follow the build on Instagram: [@arjuna.mov](#)

## Goals
- Learn ECE, mechanical design and controls by building every layer myself
- Grip odd shapes with a multi-tentacle gripper instead of a standard claw
- Reach 0.5 mm repeatability on a student budget

I did some "needsfinding". Honestly, it was based on what I thought was within my budget and what I thought would be interesting. I wanted a high precision robotic arm with a unique way of gripping various objects. I'm aiming to increase the accuracy over time.

## Specs (Target)
| Spec | Target |
|---|---|
| Degrees of freedom | 7 (base, shoulder, telescoping boom, elbow, 3-axis wrist) |
| Reach | ~8 in minimum, 2 ft maximum |
| Payload | 2 lb typical, 2.5 lb max |
| Repeatability | 0.5 mm |
| Gripper | Tentacle-style wrapping gripper |
| Budget | ~$1,100 (cap $1,300) | (Budget will highly likely change as I do more research)

## Accuracy Roadmap
1. Basic joint calibration
2. Camera-based calibration
3. Live camera correction (closed-loop vision)

## Tech Stack
- **CAD / Mechanical:** 3D-printed structure, [CAD tool]
- **Electronics:** Custom PCBs designed in EasyEDA, custom motor drivers
- **Firmware:** C
- **Software / Kinematics:** Python (inverse kinematics, calibration, vision)
