# Python DoBot Magician Controller Based on DobotDll
# reference: https://github.com/SERLatBTH/StarterGuide-Dobot-Magician-with-Python


import os
import sys
import threading
import time
from ctypes import cdll

from pynput import keyboard

import DobotDllType as dType

# sys.path.insert(1,'./DLL')


class DoBotController:
    def __init__(self, homeX, homeY, homeZ):
        self.api = cdll.LoadLibrary("/usr/local/lib/libDobotDll.so")
        self.homeX = homeX
        self.homeY = homeY
        self.homeZ = homeZ
        self.homeR = 0
        self.suction = False
        self.picking = False
        self.connected = False
        self.last_idx = 0
        self.stop_event = threading.Event()
        self._emergency_thread = None

        # Connect and configure dobot
        self.dobotConnect()

        # Keyboard listener for emergency stop event
        listener = keyboard.GlobalHotKeys({
            '<ctrl>+<alt>+s': self.emergency_stop
        })
        listener.daemon = True
        listener.start()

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
                dType.ClearAllAlarmsState(self.api)
                
                dType.SetPTPJointParams(self.api,100,100,100,100,100,100,100,100,isQueued = 0) # Configures maximum joint-space velocities and accelerations.
                dType.SetPTPCoordinateParams(self.api,100,100,100,100,isQueued = 0) # Sets maximum Cartesian-space movement limits.
                dType.SetPTPJumpParams(self.api, 20, 150, isQueued = 0) # Defines the characteristics of JUMP moves.
                dType.SetPTPCommonParams(self.api, 30, 30, isQueued = 0) # Applies global scaling factors to PTP motions.

                print("run home command")
                dType.SetHOMEParams(self.api, self.homeX, self.homeY, self.homeZ, 0, isQueued = 0)
                dType.SetHOMECmd(self.api, temp = 0, isQueued = 0)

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
        self.moveHome()
        dType.DisconnectDobot(self.api)
        print("Dobot disconnected")

    # Return true if task is still running
    def taskStatus(self):
        if self.stop_event.is_set():
            return False
        current_idx = dType.GetQueuedCmdCurrentIndex(self.api)[0]
        print(f"last index:{self.last_idx}, current index:{current_idx}")
        return current_idx < self.last_idx

    # Move to home location
    def moveHome(self):
        return self.moveLinear(self.homeX, self.homeY, self.homeZ, 0)

    # Toggle suction cup
    def suctionToggle(self):
        if(self.suction):
            self.suction = False
            return dType.SetEndEffectorSuctionCup(self.api, enableCtrl = True, on = False, isQueued = 1)
        else:
            self.suction = True
            return dType.SetEndEffectorSuctionCup(self.api, enableCtrl = True, on = True, isQueued = 1)

    # def suctionOff(self):
    #     dType.SetQueuedCmdClear(self.api)
    #     dType.SetEndEffectorSuctionCup(self.api, enableCtrl=True, on = False, isQueued=1)
    #     dType.SetQueuedCmdStartExec(self.api)
    #     time.sleep(2)
    #     dType.SetQueuedCmdStopExec(self.api)
    #     return print("suction off manually")

    def pickToggle(self):
        return

    # Jump move based on x, y, z and r
    def moveJump(self, x, y, z, r):
        return dType.SetPTPCmd(self.api, dType.PTPMode.PTPJUMPXYZMode, x, y, z, r, isQueued = 1)

    # Linear move based on x, y, z and r
    def moveLinear(self, x, y, z, r):
        return dType.SetPTPCmd(self.api, dType.PTPMode.PTPMOVLXYZMode, x,  y, z, r, isQueued = 1)

    def pickAndPlace(self, objectX, objectY, objectZ, targetX, targetY, targetZ):
        print("Start pick and place")
        # dType.SetQueuedCmdStartDownload(self.api, totalLoop=1, linePerLoop=5)

        last_idx = self.moveJump(objectX, objectY, objectZ, 0)[0]
        last_idx = self.suctionToggle()[0]
        last_idx = self.moveJump(targetX, targetY, targetZ, 0)[0]
        last_idx = self.suctionToggle()[0]
        last_idx = self.moveHome()[0]

        self.last_idx = last_idx
        # dType.SetQueuedCmdStopDownload(self. api)
        dType.SetQueuedCmdStartExec(self.api)
        try:
            while self.taskStatus():
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("KeyboardInterrupt caught; triggering emergency stop")
            self.emergency_stop()
        dType.SetQueuedCmdStopExec(self.api)
        print("motion finished")
        self.last_idx = last_idx
        return last_idx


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

