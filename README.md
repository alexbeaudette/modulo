# agilex_stack

A visual, profile-driven ROS 2 platform for simulating, driving, and running autonomy on wheeled robots.

I built this hoping to make getting into robotics and ROS 2 a lot less painful. Instead of digging through launch files and hardcoded parameters every time you change a robot, everything here is driven by a saved JSON profile. Build your robot in the GUI, test it in simulation, and switch to real hardware using the exact same workflow.

I’ve tailored this around what feels cleanest and easiest for my own workflow, and I'd love for people to play with it, break it, adapt it to their own robots, and help it grow.

<!-- Add a screenshot or short GIF of the driving app or Vehicle Builder here! -->
<!-- ![App preview](docs/images/preview.png) -->

---

## Quick start

```bash
./scripts/setup.sh          # install dependencies and build (first time)
./launch.sh                 # open the driving app
./launch_vehicle_builder.sh # open the standalone robot profile editor
```
