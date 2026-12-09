"""Initialise a Crazyflie drone and immediately stop, without running any tasks, to test the initialisation process."""

from drone_gym.drone import Drone
from drone_gym.utils.vicon_position_source import ViconPositionSource
import time

# Configure the Vicon position source for this drone
position_source = ViconPositionSource(
    object_name="Crzayme_0",
    label="drone_0",
)

# Initialize the physical drone
drone = Drone(
    agent_id="drone_0",
    position_source=position_source,
)

# Stop the drone
drone.stop()
