# Python DoBot Magician Controller Based on DobotDll
# reference: https://github.com/SERLatBTH/StarterGuide-Dobot-Magician-with-Python


import os
import sys
import threading
import time
from ctypes import byref, cdll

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

        # Connect and configure dobot
        self.dobotConnect()

    # def __del__(self):
    #     print("[ROBOT]      Object deleted")
    #     self.dobotDisconnect()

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
                # dType.ClearAllAlarmsState(self.api)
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

    # # Return true if task is still running
    # def taskStatus(self):
    #     if self.stop_event.is_set():
    #         return False
    #     current_idx = dType.GetQueuedCmdCurrentIndex(self.api)[0]
    #     print(f"last index:{self.last_idx}, current index:{current_idx}")
    #     return current_idx < self.last_idx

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
        self.moveJump(self.homeX, self.homeY, self.homeZ, self.homeR)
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
        # if (dType.GetEndEffectorGripper(self.api)[0] == 0):
        #     print("Gripper opened successfully")
        # else:
        #     print("Failed to open gripper")

    def gripperClose(self):
        dType.SetEndEffectorGripperEx(self.api, enableCtrl = True, on = True, isQueued = 1)
        dType.SetWAITCmd(self.api, waitTime=1, isQueued=0)  # 2 s delay
        state = dType.GetEndEffectorGripper(self.api)[0]
        print(f"[GRIPPER]    Close {'✔' if state==1 else '✘'}")
        # if (dType.GetEndEffectorGripper(self.api)[0] == 1):
        #     print("Gripper closed successfully")
        # else:
        #     print("Failed to close gripper")


    def gripperOff(self):
        dType.SetEndEffectorGripperEx(self.api, enableCtrl = False, on = False, isQueued = 1)
        dType.SetWAITCmd(self.api, waitTime=1, isQueued=0)  # 2 s delay
        state = dType.GetEndEffectorGripper(self.api)[0]
        print(f"[GRIPPER]    Off   {'✔' if state==0 else '✘'}")
        # if (dType.GetEndEffectorGripper(self.api)[0] == 0):
        #     print("Gripper turned off successfully")
        # else:
        #     print("Failed to turn off gripper")

    # Jump move based on x, y, z and r
    def moveJump(self, x, y, z, r):
        # dType.SetPTPCmdEx(self.api, dType.PTPMode.PTPJUMPXYZMode, x, y, z, r, isQueued = 1)
        self.moveLinear(x, y, z + 30, r)
        self.moveLinear(x, y, z, r)
        self.moveLinear(x, y, z + 30, r)


    # Linear move based on x, y, z and r
    def moveLinear(self, x, y, z, r):
        dType.SetPTPCmdEx(self.api, dType.PTPMode.PTPMOVLXYZMode, x, y, z, r, isQueued = 1)

    # def pickAndPlace(self, objectX, objectY, objectZ, targetX, targetY, targetZ):
    #     print("Start pick and place")
    #     # dType.SetQueuedCmdStartDownload(self.api, totalLoop=1, linePerLoop=5)

    #     last_idx = self.moveJump(objectX, objectY, objectZ, 0)[0]
    #     last_idx = self.suctionToggle()[0]
    #     last_idx = self.moveJump(targetX, targetY, targetZ, 0)[0]
    #     last_idx = self.suctionToggle()[0]
    #     last_idx = self.moveHome()[0]

    #     self.last_idx = last_idx
    #     # dType.SetQueuedCmdStopDownload(self. api)
    #     dType.SetQueuedCmdStartExec(self.api)
    #     try:
    #         while self.taskStatus():
    #             time.sleep(0.05)
    #     except KeyboardInterrupt:
    #         print("KeyboardInterrupt caught; triggering emergency stop")
    #         self.emergency_stop()
    #     dType.SetQueuedCmdStopExec(self.api)
    #     print("motion finished")
    #     self.last_idx = last_idx
    #     return last_idx

    def pickAndPlace(self, objectX, objectY, objectZ, objectR,
                           targetX, targetY, targetZ, targetR):
        """
        A fully blocking pick-and-place using the Dobot Magician 'Ex' APIs.
        This will home, jump to the object, pick it, jump to the target, release,
        and then return home—waiting for each step to finish before proceeding.
        """
        # 1) Clear any stale state/alarms
        dType.SetQueuedCmdClear(self.api)
        self.clear_and_check_alarms()

        try:
            self.moveHome()
            self.get_current_pose()

            self.gripperOpen()

            self.moveLinear(objectX, objectY, objectZ + 30, objectR)
            self.moveLinear(objectX, objectY, objectZ, objectR)
            self.get_current_pose()
            self.gripperClose()
            self.moveLinear(objectX, objectY, objectZ + 30, objectR)
            # self.moveJump(objectX, objectY, objectZ, objectR)

            self.moveLinear(targetX, targetY, targetZ + 30, targetR)
            self.moveLinear(targetX, targetY, targetZ, targetR)
            self.get_current_pose()
            self.gripperOpen()
            self.moveLinear(targetX, targetY, targetZ + 30, targetR)
            # self.moveJump(targetX, targetY, targetZ, targetR)

            self.clear_and_check_alarms()

        except KeyboardInterrupt:
            self.emergency_stop()
            return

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
        # 1) clear all alarms
        # dType.ClearAllAlarmsState(self.api)

        # 2) get back the raw byte-buffer + its length
        raw, length = dType.GetAlarmsState(self.api)
        alarms = raw[:length].decode('utf-8').split(',')
        if(alarms == ['\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00']):
            print("[ALARM]      No alarms")
        else:
            print(f"[ALARM]      Active alarms      : {alarms}")
            dType.ClearAllAlarmsState(self.api)

