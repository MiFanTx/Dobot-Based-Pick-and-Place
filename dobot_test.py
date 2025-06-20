# Magician
import math

# Configuration
# Configures maximum joint-space velocities and accelerations.
dType.SetPTPJointParams(api,100,100,100,100,100,100,100,100,0)
# Sets maximum Cartesian-space movement limits.
dType.SetPTPCoordinateParams(api,100,100,100,100,0)
# Defines the characteristics of JUMP moves.
dType.SetPTPJumpParams(api, 10, 100,0)
# Applies global scaling factors to PTP motions.
dType.SetPTPCommonParams(api, 30, 30,0)

# Movement Type
jump  = dType.PTPMode.PTPJUMPXYZMode
movel = dType.PTPMode.PTPMOVLXYZMode # move linear
movej = dType.PTPMode.PTPMOVJXYZMode # move joint

# Set home
home_x, home_y, home_z, home_r = 200, 0, 75, 0  # in mm and degrees
# dType.SetHOMEParams(api, home_x, home_y, home_z, home_r)
# dType.SetHOMECmd(api, 0, 0)

# Object Position
object_x = 300
object_y = 0
object_z = -75 # Ground level
object_r = 0

# Target Position
target_x = 200
target_y = 100
target_z = -75 # Ground level
target_r = 0

def back_home():
    dType.SetPTPCmd(api, movel, home_x, home_y, home_z, home_r)
    return
    


# Main sequence
back_home()
dType.SetPTPCmd(api, jump, object_x, object_y, object_z, object_r)
dType.SetEndEffectorSuctionCup(api, True, True, True)
dType.SetPTPCmd(api, jump, target_x, target_y, target_z, target_r)
dType.SetEndEffectorSuctionCup(api, True, False, True)