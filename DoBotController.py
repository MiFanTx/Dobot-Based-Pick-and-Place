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

    def __del__(self):
        print("del disconnect")
        self.dobotDisconnect()

    # Connect to Dobot and set parameters
    def dobotConnect(self):
        if(self.connected):
            print("Dobot already connected")
            return

        else:
            state = dType.ConnectDobot(self.api, "/dev/ttyUSB0", 115200)[0] # Custom port name
            if(state == dType.DobotConnect.DobotConnect_NoError):
                print("Connect Successful")

                dType.SetQueuedCmdClear(self.api)
                # dType.ClearAllAlarmsState(self.api)
                self.clear_and_check_alarms()
                
                dType.SetPTPJointParams(self.api,100,100,100,100,100,100,100,100,isQueued = 0) # Configures maximum joint-space velocities and accelerations.
                dType.SetPTPCoordinateParams(self.api,100,100,100,100,isQueued = 0) # Sets maximum Cartesian-space movement limits.
                dType.SetPTPJumpParams(self.api, 50, 150, isQueued = 0) # Defines the characteristics of JUMP moves.
                dType.SetPTPCommonParams(self.api, 50, 50, isQueued = 0) # Applies global scaling factors to PTP motions.

                print("run home command")
                dType.SetHOMEParams(self.api, self.homeX, self.homeY, self.homeZ, self.homeR, isQueued = 0)
                dType.SetHOMECmd(self.api, temp = 0, isQueued = 0)
                dType.SetWAITCmd(self.api, waitTime=2.0, isQueued=0)  # 2 s delay

                self.connected = True
                return self.connected

            else:
                if(state == dType.DobotConnect.DobotConnect_Occupied):
                    print("Connect Fail, Device Occupied")
                else:
                    print("Connect Fail, Device Not Found")
                return self.connected

    # Return home and disconnect Dobot
    def dobotDisconnect(self):
        print("Attemp to disconnet dobot")
        # return to home first
        if self.connected:
            self.moveHome()
            dType.DisconnectDobot(self.api)
            self.connected = False
            print("Dobot disconnected")

    # # Return true if task is still running
    # def taskStatus(self):
    #     if self.stop_event.is_set():
    #         return False
    #     current_idx = dType.GetQueuedCmdCurrentIndex(self.api)[0]
    #     print(f"last index:{self.last_idx}, current index:{current_idx}")
    #     return current_idx < self.last_idx

    def get_current_pose(self):
        # 1) Prepare a Pose struct
        pose = dType.Pose()

        # 2) Call GetPose to fill it (blocking for a few ms)
        pose = dType.GetPose(self.api)
        x, y, z      = pose[0], pose[1], pose[2]              # in mm
        orientation = pose[3]                            # in degrees about the Z-axis
        joints       = pose[4:]                # J1, J2, J3, J4

        print(f"Position: ({x:.1f}, {y:.1f}, {z:.1f}) mm")
        print(f"End-effector rotation (r): {orientation:.2f}°")
        print(f"Joint angles: {joints}")

        return pose

    # Move to home location
    def moveHome(self):
        self.moveJump(self.homeX, self.homeY, self.homeZ, self.homeR)
        print("moved to home")

    # Toggle suction cup
    def suctionToggle(self):
        if(self.suction):
            self.suction = False
            return dType.SetEndEffectorSuctionCupEx(self.api, enableCtrl = True, on = False, isQueued = 1)
        else:
            self.suction = True
            return dType.SetEndEffectorSuctionCupEx(self.api, enableCtrl = True, on = True, isQueued = 1)

    def gripperClose(self):
        # if (dType.GetEndEffectorGripper(self.api)[0] == 1):
        #     print("Gripper already closed")
        # else:
            dType.SetEndEffectorGripperEx(self.api, enableCtrl = True, on = True, isQueued = 1)
            dType.SetWAITCmd(self.api, waitTime=2.0, isQueued=0)  # 2 s delay
            if (dType.GetEndEffectorGripper(self.api)[0] == 1):
                print("Gripper closed successfully")
            else:
                print("Failed to close gripper")

    def gripperOpen(self):
        # if (dType.GetEndEffectorGripper(self.api)[0] == 0):
        #     print("Gripper already opened")
        # else:
            dType.SetEndEffectorGripperEx(self.api, enableCtrl = True, on = False, isQueued = 1)
            dType.SetWAITCmd(self.api, waitTime=2.0, isQueued=0)  # 2 s delay
            if (dType.GetEndEffectorGripper(self.api)[0] == 0):
                print("Gripper opened successfully")
            else:
                print("Failed to open gripper")

    def gripperOff(self):
        # if (dType.GetEndEffectorGripper(self.api)[0] == 0):
        #     print("Gripper already opened")
        # else:
            dType.SetEndEffectorGripperEx(self.api, enableCtrl = False, on = False, isQueued = 1)
            dType.SetWAITCmd(self.api, waitTime=2.0, isQueued=0)  # 2 s delay
            if (dType.GetEndEffectorGripper(self.api)[0] == 0):
                print("Gripper opened successfully")
            else:
                print("Failed to open gripper")

    # Jump move based on x, y, z and r
    def moveJump(self, x, y, z, r):
        dType.SetPTPCmdEx(self.api, dType.PTPMode.PTPJUMPXYZMode, x, y, z, r, isQueued = 1)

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
        A fully‐blocking pick-and-place using the Dobot Magician 'Ex' APIs.
        This will home, jump to the object, pick it, jump to the target, release,
        and then return home—waiting for each step to finish before proceeding.
        """
        # 1) Clear any stale state/alarms
        dType.SetQueuedCmdClear(self.api)
        # dType.ClearAllAlarmsState(self.api)
        self.clear_and_check_alarms()

        try:

            self.moveHome()
            self.get_current_pose()

            self.gripperOpen()

            dType.SetPTPCmdEx(self.api,
                            dType.PTPMode.PTPJUMPXYZMode,
                            objectX, objectY, objectZ, objectR,
                            isQueued=1)
            print("moved to object")
            self.get_current_pose()

            # dType.SetPTPCmdEx(self.api,
            #                 dType.PTPMode.PTPMOVLXYZMode,
            #                 self.homeX, self.homeY, self.homeZ, 25,
            #                 isQueued=1)


            self.gripperClose()

            # self.gripperClose()
            
            dType.SetPTPCmdEx(self.api,
                              dType.PTPMode.PTPJUMPXYZMode,
                              targetX, targetY, targetZ, targetR,
                              isQueued=1)
            print("moved to target")
            self.get_current_pose()

            # dType.SetPTPCmdEx(self.api,
            #                 dType.PTPMode.PTPMOVLXYZMode,
            #                 self.homeX, self.homeY, self.homeZ, 25,
            #                 isQueued=1)

            self.gripperOpen()

            print(dType.GetEndEffectorGripper(self.api))
            dType.SetEndEffectorGripperEx(self.api, enableCtrl = False, on = False, isQueued = 1)
            dType.SetWAITCmd(self.api, waitTime=2.0, isQueued=0)  # 2 s delay

        except KeyboardInterrupt:
            self.emergency_stop()
            return

    # Emergency STOP 
    def emergency_stop(self):
        print("⚠️ Controller forcing stop")
        self.stop_event.set()
        # spawn non-daemon handler
        self._emergency_thread = threading.Thread(target=self._emergency_handler, daemon=False)
        self._emergency_thread.start()
        return

    def _emergency_handler(self):
        # Force-stop the Dobot queue
        dType.SetQueuedCmdForceStopExec(self.api)
        dType.SetQueuedCmdStopExec(self.api)
        print("emergency handler called")
        try:
            dType.DisconnectDobot(self.api)
            print("emergency stop disconnect")
        except Exception as e:
            print("Emergency handler error:", e)
        os._exit(1)

    def clear_and_check_alarms(self):
        # 1) clear all alarms
        # dType.ClearAllAlarmsState(self.api)

        # 2) get back the raw byte-buffer + its length
        raw, length = dType.GetAlarmsState(self.api)
        alarms = raw[:length].decode('utf-8').split(',')
        print("Active alarms:", alarms)
        dType.ClearAllAlarmsState(self.api)

