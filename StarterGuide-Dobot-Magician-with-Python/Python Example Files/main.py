import DoBotController as Dobot


def main():
    homeX, homeY, homeZ = 200, 0, 75
    ctrl = Dobot.DoBotController(homeX, homeY, homeZ)

    objectX, objectY, objectZ = 300, 0  , -75
    targetX, targetY, targetZ = 200, 100, -75

    # ctrl.pickAndPlace(objectX, objectY, objectZ, targetX, targetY, targetZ)
    return

main()