import sys
import time

import DoBotController as Dobot


def main():
    global ctrl
    homeX, homeY, homeZ = 200, 0, 75
    ctrl = Dobot.DoBotController(homeX, homeY, homeZ)

    objectX, objectY, objectZ = 300, 0  , 0
    targetX, targetY, targetZ = 200, 100, 0
    # ctrl.suctionOff()

    last_idx = ctrl.pickAndPlace(objectX, objectY, objectZ, targetX, targetY, targetZ)
    # while ctrl.taskStatus(): # if task unfinished
    #     print("unfinished, waiting")
    #     time.sleep(0.05)
    ctrl.dobotDisconnect()
    return

main()