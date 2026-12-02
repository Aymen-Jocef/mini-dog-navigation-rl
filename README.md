# Mini Dog Navigation (Isaac Lab RL)

Reinforcement learning environments for a small 12-servo quadruped robot with a 360° lidar,
built with Isaac Lab and trained with PPO (rsl_rl).

The robot learns to reach a goal while avoiding obstacles, using two policies:

```
navigation policy (10 Hz)  --->  walking policy (60 Hz)  --->  12 servos
lidar + goal position           forward speed + turn rate
```

## Files

**`mini_dog_walk.py`**: walking policy (low level)
- Learns to follow a velocity command (forward speed + yaw rate) on flat ground.
- Trot gait guided by a gait clock and reward terms (velocity tracking, foot clearance, slip, posture...).
- Servo model based on the DS3225 datasheet, real robot mass (1.9 kg), sensor noise and friction/mass randomization for sim-to-real.
- 1024 robots in parallel for training.

**`mini_dog_nav.py`**: navigation policy (high level)
- Uses the trained walking policy (frozen) and only learns which speed and turn rate to send.
- Each robot gets a random 6×6 m arena with boxes; start and goal are random every episode.
- Observations: 36 lidar sectors, goal distance/direction, yaw rate, last command.
- Rewards: progress to the goal, success, collision/fall penalties, keeping distance from obstacles.
- 512 robots in parallel for training.

Both use an asymmetric actor-critic: the actor only gets what the real robot can measure,
the critic also gets simulation-only information during training.
