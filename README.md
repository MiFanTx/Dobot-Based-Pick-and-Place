# Hybrid Vision-Guided Pick-and-Place System
 
A **low-cost, modular robotic pick-and-place system** combining classical vision (ArUco, colour segmentation) with modern neural depth/pose estimation (Depth-Anything V2, FoundationPose).  

---


## Project Overview

This project demonstrates a **bench-top warehouse-style pick-and-place system** using:
<img width="800" height="600" alt="image" src="https://github.com/user-attachments/assets/938343d6-2fcd-468c-95c3-3dc9305c7f9c" />


- **Intel RealSense D435i** (RGB + depth camera in overhead eye-to-hand setup)  
- **Dobot Magician** 4-DoF robotic arm with a parallel gripper  
- A **hybrid perception pipeline** integrating:
  - **ArUco fiducial detection** for robust pose estimation  
  - **Colour segmentation** for engineered cues (zones/objects)  
  - **Depth-Anything V2** for monocular depth inference  
  - **FoundationPose** for generalisable 6-DoF object pose estimation  (Work In Progress)

By fusing engineered and learned methods, the system achieves **millimetre-level calibration, robust object localisation, and reliable pick-and-place execution** with accessible hardware.


---

## Repository Structure

```text
.
├── main.py                   # Orchestrator: opens camera, runs detection loop, triggers pick-and-place
├── CameraController.py       # RealSense I/O, chessboard calibration (K, D, extrinsics), ArUco pose, dashboard
├── DepthController.py        # Depth-Anything V2 wrapper: metric/relative depth, display colormaps
├── DoBotController.py        # Dobot Magician control (connect, homing, moves, gripper, emergency stop)
├── FoundationPoseClient.py   # HTTP client for FoundationPose service (/set_reference, /infer)
├── checkpoints/              # Place DA-V2 weights here (not committed)
│   └── depth_anything_v2_*.pth
└── README.md
```


---

## Features

- **Chessboard calibration** (camera intrinsics + camera-to-robot extrinsics)  
- **Hybrid object detection** (ArUco, colour, FoundationPose)  
- **Monocular depth estimation** via Depth-Anything V2  
- **Dobot control interface** with safety (homing, emergency stop, alarms)  
- **Dashboard display** with RGB, detection overlays, depth maps  

---

## Example Outputs

- **Calibration process**  
<img width="800" height="600" alt="image" src="https://github.com/user-attachments/assets/b6153ef6-549b-41e3-84d1-e744c5315c12" />


- **Dashboard during operation**  
<img width="800" height="600" alt="image" src="https://github.com/user-attachments/assets/d771565b-7ff3-4a35-8de7-c91dcdb8d129" />

---

## 🎥 Demo Video

Check out this demonstration of the system in action:



[![Watch the demo](https://img.youtube.com/vi/jqji2QYK3-4/0.jpg)](https://youtu.be/jqji2QYK3-4)

Or view it directly on YouTube:

https://youtu.be/jqji2QYK3-4


---

## Author

**Yide (David) Fan**  
School of Computer Science & Electronic Engineering, University of Essex  
MSc Final Project (CE901/CE902), 2024–2025

- Email: mifantx@hotmail.com
- GitHub: [https://github.com/MiFanTx](https://github.com/MiFanTx)

### Acknowledgements
- Academic supervisor: **Prof. Dongbing Gu** 
