# Python DoBot Magician Controller Based on DobotDll
# reference: https://github.com/SERLatBTH/StarterGuide-Dobot-Magician-with-Python


# import sys
# sys.path.insert(1,'./DLL')
import time
from ctypes import cdll

import DobotDllType as dType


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
        self.dobotConnect()

    def __del__(self):
        self.dobotDisconnect()
    
    # Connect to Dobot and set parameters
    def dobotConnect(self):
        if(self.connected):
            print("Dobot already connected")
        else:
            state = dType.ConnectDobot(self.api, "/dev/ttyUSB0", 115200)[0] # Custom port name
            if(state == dType.DobotConnect.DobotConnect_NoError):
                print("Connect Successful")

                dType.SetQueuedCmdClear(self.api)
                # dType.ClearAllAlarmsState(api)
                
                dType.SetPTPJointParams(self.api,100,100,100,100,100,100,100,100,isQueued = 0) # Configures maximum joint-space velocities and accelerations.
                dType.SetPTPCoordinateParams(self.api,100,100,100,100,isQueued = 0) # Sets maximum Cartesian-space movement limits.
                dType.SetPTPJumpParams(self.api, 20, 150, isQueued = 0) # Defines the characteristics of JUMP moves.
                dType.SetPTPCommonParams(self.api, 30, 30, isQueued = 0) # Applies global scaling factors to PTP motions.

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

    # Move to home location
    def moveHome(self):
        return self.moveLinear(self.homeX, self.homeY, self.homeZ, 0)

    # Toggle suction cup
    def suctionToggle(self):
        if(self.suction):
            return dType.SetEndEffectorSuctionCup(self.api, enableCtrl = True, on = False, isQueued = 1)
        else:
            return dType.SetEndEffectorSuctionCup(self.api, enableCtrl = True, on = True, isQueued = 1)

    def pickToggle(self):
        return

    # Jump move based on x, y, z and r
    def moveJump(self, x, y, z, r):
        return dType.SetPTPCmd(self.api, dType.PTPMode.PTPJUMPXYZMode, x, y, z, r, isQueued = 1)

    # Linear move based on x, y, z and r
    def moveLinear(self, x, y, z, r):
        return dType.SetPTPCmd(self.api, dType.PTPMode.PTPMOVLXYZMode, x,  y, z, r, isQueued = 1)

    def queueState(self):
        dType.GetQueuedCmdCurrentIndex(self.api)

    def pickAndPlace(self, objectX, objectY, objectZ, targetX, targetY, targetZ):
        print("Start pick and place")
        dType.SetQueuedCmdClear(self.api)
        # dType.SetQueuedCmdStartDownload(self.api, totalLoop=1, linePerLoop=5)
        last_idx = self.moveJump(objectX, objectY, objectZ, 0)[0]
        last_idx = self.suctionToggle()[0]
        print(self.suction)
        last_idx = self.moveJump(targetX, targetY, targetZ, 0)[0]
        last_idx = self.suctionToggle()[0]
        print(self.suction)
        last_idx = self.moveHome()[0]
        # dType.SetQueuedCmdStopDownload(self. api)
        dType.SetQueuedCmdStartExec(self.api)
        while dType.GetQueuedCmdCurrentIndex(self.api)[0] < last_idx:
            print("unfinished, waiting")
            time.sleep(0.01)
        dType.SetQueuedCmdStopExec(self.api)
        print("motion finished")
        return


        #Emergency STOP required









