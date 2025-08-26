# Python DoBot Magician Controller Based on DobotDll
# reference: https://github.com/SERLatBTH/StarterGuide-Dobot-Magician-with-Python


import os
import sys
import threading
import time
from ctypes import byref, cdll

import numpy as np

import DobotDllType as dType

# sys.path.insert(1,'./DLL')


class DoBotController:
    def __init__(self, homeX, homeY, homeZ, homeR):
        self.api = cdll.LoadLibrary("/usr/local/lib/libDobotDll.so")
        self.homeX = homeX
        self.homeY = homeY
        self.homeZ = homeZ
        self.homeR = homeR
        self.suction = False
        self.picking = False
        self.connected = False
        # self.last_idx = 0
        self.stop_event = threading.Event()
        self._emergency_thread = None
        self._yaw_limit  = 150        # physical joint limit (‑150 … +150)
        self._grip_off   = 25         # natural offset of gripper claws
        self._flip_tol   = 15         # deg – how much “wiggle room” we accept


        # Connect and configure dobot
        self.dobotConnect()

    def __del__(self):
        print("[ROBOT]      Object deleted")
        self.dobotDisconnect()

    # Connect to Dobot and set parameters
    def dobotConnect(self):
        if(self.connected):
            print("[ROBOT]      Already connected")
            return

        else:
            state = dType.ConnectDobot(self.api, "/dev/ttyUSB0", 115200)[0] # Custom port name
            if(state == dType.DobotConnect.DobotConnect_NoError):
                print("[ROBOT]      Connected successfully")

                dType.SetQueuedCmdClear(self.api)
                self.clear_and_check_alarms()
                
                print("[ROBOT]      Configuring motion params")
                dType.SetPTPJointParams(self.api,100,100,100,100,100,100,100,100,isQueued = 0) # Configures maximum joint-space velocities and accelerations.
                dType.SetPTPCoordinateParams(self.api,100,100,100,100,isQueued = 0) # Sets maximum Cartesian-space movement limits.
                dType.SetPTPJumpParams(self.api, 30, 200, isQueued = 0) # Defines the characteristics of JUMP moves.
                dType.SetPTPCommonParams(self.api, 50, 50, isQueued = 0) # Applies global scaling factors to PTP motions.

                print("[ROBOT]      Robot initialising…")
                dType.SetHOMEParams(self.api, self.homeX, self.homeY, self.homeZ, self.homeR, isQueued = 0)
                dType.SetHOMECmd(self.api, temp = 0, isQueued = 0)
                dType.SetWAITCmd(self.api, waitTime=2.0, isQueued=0)  # 2 s delay

                self.connected = True
                print("-----------------------------------Robot Ready-------------------------------------")
                return self.connected

            else:
                if(state == dType.DobotConnect.DobotConnect_Occupied):
                    print("[ROBOT]      Connect Fail, Device Occupied")
                else:
                    print("[ROBOT]      Connect Fail, Device Not Found")
                return self.connected

    # Return home and disconnect Dobot
    def dobotDisconnect(self):
        print("[ROBOT]      Disconnecting Dobot…")
        # return to home first
        if self.connected:
            self.moveHome()
            self.gripperOff()
            dType.DisconnectDobot(self.api)
            self.connected = False
        print("[ROBOT]      Dobot disconnected")

    def get_current_pose(self):
        pose = dType.Pose()
        pose = dType.GetPose(self.api)
        x, y, z      = pose[0], pose[1], pose[2]          # in mm
        orientation  = pose[3]                            # in degrees about the Z-axis
        joints       = pose[4:]                           # J1, J2, J3, J4

        print(f"[POSE]       Position          : {x:.1f}, {y:.1f}, {z:.1f} mm")
        print(f"[POSE]       Rotation (r)      : {orientation:.2f}°")
        print(f"[POSE]       Joint angles      : {', '.join(f'{j:.1f}' for j in joints)}")

        return pose

    # Move to home location
    def moveHome(self):
        self.moveLinear(self.homeX, self.homeY, self.homeZ, self.homeR)
        print("[ROBOT]      Moved to home")

    # Toggle suction cup
    def suctionToggle(self):
        if(self.suction):
            self.suction = False
            return dType.SetEndEffectorSuctionCupEx(self.api, enableCtrl = True, on = False, isQueued = 1)
        else:
            self.suction = True
            return dType.SetEndEffectorSuctionCupEx(self.api, enableCtrl = True, on = True, isQueued = 1)

    def gripperOpen(self):
        dType.SetEndEffectorGripperEx(self.api, enableCtrl = True, on = False, isQueued = 1)
        dType.SetWAITCmd(self.api, waitTime=1, isQueued=0)  # 2 s delay
        state = dType.GetEndEffectorGripper(self.api)[0]
        print(f"[GRIPPER]    Open {'✔' if state==0 else '✘'}")

    def gripperClose(self):
        dType.SetEndEffectorGripperEx(self.api, enableCtrl = True, on = True, isQueued = 1)
        dType.SetWAITCmd(self.api, waitTime=1, isQueued=0)  # 2 s delay
        state = dType.GetEndEffectorGripper(self.api)[0]
        print(f"[GRIPPER]    Close {'✔' if state==1 else '✘'}")


    def gripperOff(self):
        dType.SetEndEffectorGripperEx(self.api, enableCtrl = False, on = False, isQueued = 1)
        dType.SetWAITCmd(self.api, waitTime=1, isQueued=0)  # 2 s delay
        state = dType.GetEndEffectorGripper(self.api)[0]
        print(f"[GRIPPER]    Off   {'✔' if state==0 else '✘'}")

    # Jump move based on x, y, z and r
    def moveJump(self, x, y, z, r):
        # dType.SetPTPCmdEx(self.api, dType.PTPMode.PTPJUMPXYZMode, x, y, z, r, isQueued = 1)
        self.moveLinear(x, y, z + 30, r)
        self.moveLinear(x, y, z, r)
        self.moveLinear(x, y, z + 30, r)


    # Linear move based on x, y, z and r
    def moveLinear(self, x, y, z, r):
        dType.SetPTPCmdEx(self.api, dType.PTPMode.PTPMOVLXYZMode, x, y, z, r, isQueued = 1)

    def pickAndPlace(self, objectX, objectY, objectZ, objectR,
                           targetX, targetY, targetZ, targetR):
        # 1) Clear any stale state/alarms
        dType.SetQueuedCmdClear(self.api)
        self.clear_and_check_alarms()

        try:
            oR = self.select_gripper_angle(objectR)
            tR = self.select_gripper_angle(targetR)
        except ValueError as e:
            print(f"[ANGLE ERROR] {e}")
            return False

        try:
            self.moveHome()
            self.get_current_pose()

            self.gripperOpen()

            self.moveLinear(objectX, objectY, objectZ + 30, oR)
            self.moveLinear(objectX, objectY, objectZ, oR)
            self.get_current_pose()
            self.gripperClose()
            self.moveLinear(objectX, objectY, objectZ + 30, oR)

            self.moveLinear(targetX, targetY, targetZ + 30, tR)
            self.moveLinear(targetX, targetY, targetZ, tR)
            self.get_current_pose()
            self.gripperOpen()
            self.moveLinear(targetX, targetY, targetZ + 30, tR)

            self.clear_and_check_alarms()

        except KeyboardInterrupt:
            self.emergency_stop()
            return
        
        return True

    def select_gripper_angle(self, yaw_cam_deg, limit=None, offset=None, flip_tolerance=None):
        limit   = self._yaw_limit if limit  is None else limit
        offset  = self._grip_off  if offset is None else offset
        flip_tolerance = self._flip_tol if flip_tolerance is None else flip_tolerance

        yaw0 = (yaw_cam_deg + 180.0) % 360.0 - 180.0
        opts = [yaw0, yaw0 - 180.0 if yaw0 > 0 else yaw0 + 180.0]
        for raw in opts:
            cmd = raw + offset
            if -limit <= cmd <= limit:
                return float(cmd)
        best = min(opts, key=lambda r: abs((r + offset) - np.clip(r + offset, -limit, limit)))
        gap  = abs((best + offset) - np.clip(best + offset, -limit, limit))
        if gap <= flip_tolerance:
            return float(np.clip(best + offset, -limit, limit))
        raise ValueError(f"Yaw {yaw_cam_deg:.1f}° cannot be reached within ±{limit}° (offset {offset}°).")


    # Emergency STOP 
    def emergency_stop(self):
        print("[EMERGENCY]  STOP button pressed! Forcing halt…")
        self.stop_event.set()
        # spawn non-daemon handler
        self._emergency_thread = threading.Thread(target=self._emergency_handler, daemon=False)
        self._emergency_thread.start()
        return

    def _emergency_handler(self):
        # Force-stop the Dobot queue
        dType.SetQueuedCmdForceStopExec(self.api)
        dType.SetQueuedCmdStopExec(self.api)
        try:
            dType.DisconnectDobot(self.api)
            print("[EMERGENCY]  Dobot disconnected")
        except Exception as e:
            print("Emergency handler error:", e)
        os._exit(1)

    def clear_and_check_alarms(self):
        raw, length = dType.GetAlarmsState(self.api)
        alarms = raw[:length].decode('utf-8').split(',')
        if(alarms == ['\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00']):
            print("[ALARM]      No alarms")
        else:
            print(f"[ALARM]      Active alarms      : {alarms}")
            dType.ClearAllAlarmsState(self.api)