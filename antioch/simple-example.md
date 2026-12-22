A Simple Example
Drive a warehouse robot and check its behavior with scenarios and suites

Let's load NVIDIA's Small Warehouse scene and Nova Carter robot in Isaac Sim, then have the robot drive two meters forward and stop near a target position. First, we'll run the simulation as a Python script on an Antioch session and watch it in the console. Then, we'll reuse the same code in a scenario that checks whether the robot is able to reach the same target position at different speeds, and run those tests together as a suite.

Use the warehouse-sim project from Install and Sign In, with its Python environment active.

Initialize the Antioch Project
From the project directory, run:

bash
antioch init
This creates antioch.yaml, a Dockerfile, and starter Python files for Isaac Sim. We'll replace the starter simulation with our warehouse code below. The Dockerfile defines the service image, which includes Isaac Sim and its dependencies. Antioch uses the sync mapping in antioch.yaml to copy our source files into the sim service at /workspace/project. Because the source files are copied separately, we can edit Python locally and run it again without rebuilding the image. The project guide explains how to choose which files sync.

Build the Warehouse Simulation
Create src/warehouse.py. We'll load the scene and robot from Isaac Sim's asset library and place the robot at x = -3 m. The drive_to_target function drives it toward x = -1 m, slows it down, and stops it. The function returns the robot's final position so our script can print it and our scenario can check it.

python
import antioch


def drive_to_target(speed_mps: float = 0.4) -> tuple[float, float]:
    """Drive a Nova Carter from x=-3 m to a target position at x=-1 m."""
    import numpy as np
    from isaacsim.core.experimental.utils.stage import add_reference_to_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.robot.wheeled_robots.controllers.differential_controller import DifferentialController
    from isaacsim.robot.wheeled_robots.robots.wheeled_robot import WheeledRobot
    from isaacsim.storage.native import get_assets_root_path

    root = get_assets_root_path()
    add_reference_to_stage(usd_path=root + "/Isaac/Environments/Simple_Warehouse/warehouse.usd", path="/World/Warehouse")
    set_camera_view(eye=[-6.0, -5.0, 4.0], target=[-1.5, 0.0, 0.5])
    world = antioch.world()
    robot = world.scene.add(WheeledRobot(
        prim_path="/World/Carter",
        name="carter",
        wheel_dof_names=["joint_wheel_left", "joint_wheel_right"],  # pyright: ignore[reportArgumentType]
        create_robot=True,
        usd_path=root + "/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd",
        position=np.array([-3.0, 0.0, 0.0]),
    ))
    controller = DifferentialController(
        name="drive", wheel_radius=0.14, wheel_base=0.413,
    )
    world.reset()

    # Slow down as we approach the target position, then command a stop.
    for step in range(1200):
        x = float(robot.get_world_pose()[0][0])
        remaining = -1.0 - x
        speed = min(speed_mps, remaining) if remaining > 0.05 else 0.0
        robot.apply_wheel_actions(controller.forward(np.array([speed, 0.0])))
        world.step(render=step % 3 == 0)

    robot.apply_wheel_actions(controller.forward(np.array([0.0, 0.0])))
    for _ in range(60):
        world.step(render=True)
    position = robot.get_world_pose()[0]
    return float(position[0]), float(position[1])
The wheel names, radius, and spacing match the Nova Carter model. The controller converts the requested forward speed into commands for the two wheels. On each step, our code reads the robot's position, reduces its speed as it approaches the target, and advances the physics simulation. At 60 physics steps per simulated second, the driving loop covers 20 seconds.

antioch.world() returns Isaac Sim's own World object. We keep Isaac imports inside the function so they run after the simulator starts. This also lets Antioch import the file on your computer without Isaac installed. Working Interactively covers startup, timing, and Isaac's native objects in more depth.

Both assets come from NVIDIA's library. To explore other scenes, see Isaac Sim environments. You can also load your team's models.

Run the Simulation
Replace src/main.py with this script:

python
import antioch
from warehouse import drive_to_target


def main() -> None:
    """Start Isaac Sim and drive to the target position."""
    antioch.start_simulation(antioch.SimulationConfig(physics_dt=1 / 60))
    final_x, final_y = drive_to_target(speed_mps=0.4)
    print(f"Robot stopped at ({final_x:.2f}, {final_y:.2f}) m")

    # Keep the final pose visible for ten seconds before the script exits.
    from time import monotonic
    until = monotonic() + 10
    while monotonic() < until:
        antioch.world().step(render=True)


if __name__ == "__main__":
    main()
start_simulation starts Isaac Sim inside the service. SimulationConfig sets its physics timing and can also enable extensions or pass native Isaac flags. See Configure the Engine when you need those options.

Start a session:

bash
antioch session new
Note the session ID it prints. Open the Antioch console and go to Mission Control so you're ready to select the stream. Then run:

bash
antioch service exec --stream -- python src/main.py
session new builds or reuses the service image and starts the containers. service exec then syncs your files and runs the script in the session. The --stream flag enables the livestream in Mission Control. Leave it out when you only need terminal output or saved results.

Select the session's stream in Mission Control to watch the robot. Loading Isaac and the robot may take a little while on the first run. After driving, the script prints the final position and keeps the scene visible for ten seconds. The session stays ready for another command after the script exits.

The Nova Carter robot in the warehouse, streaming in Mission Control.

Local project

pyproject.toml
antioch.yaml
Dockerfile
src/main.py
src/warehouse.py
src/scenarios.py
Build and start
Session

Your services on cloud compute

sim
Isaac and simulation code
Edit locally → sync files → run again in the same session
When the script exits, the session stays ready for another command. Release the session when you're done to free its compute.
Try a Change
Change speed_mps=0.4 in src/main.py to speed_mps=0.6, then rerun the same service exec command. Antioch syncs the edit to the existing session, so this source change needs no new build. To inspect and change objects between steps, you can also work through the scene in Jupyter.

The robot should approach faster while still stopping near the same target position. Watching the stream helps you spot the difference; a scenario lets you check the final position each time you change the code.

Turn the Script into a Scenario
Now that we've tried the simulation interactively, let's give it inputs and checks we can repeat. Replace src/scenarios.py with the following. It calls the same driving function, adds a speed parameter, and checks where the robot stopped:

python
import antioch
from warehouse import drive_to_target


@antioch.scenario(
    tags=["warehouse"],
    config=antioch.SimulationConfig(physics_dt=1 / 60),
    cases=[
        antioch.case({"speed_mps": 0.25}, id="slow"),
        antioch.case({"speed_mps": 0.6}, id="fast"),
    ],
)
def warehouse_delivery(
    run: antioch.ScenarioRun,
    speed_mps: float = antioch.param(0.4, ge=0.1, le=0.8, description="Maximum forward speed in meters per second"),
) -> None:
    """Check that the robot stops near its target position."""
    final_x, final_y = drive_to_target(speed_mps)
    run.add_result("final_x_m", final_x)
    run.add_result("final_y_m", final_y)
    run.check("reached the target position", abs(final_x + 1.0) < 0.15, detail=f"Final x: {final_x:.3f} m; target: -1.000 m")
    run.check("finished on the straight path", abs(final_y) < 0.2, detail=f"Final y: {final_y:.3f} m")
Antioch starts Isaac before calling a scenario, so this function doesn't call start_simulation; the decorator supplies the same simulation settings and declares two named cases. run.add_result saves a measurement, and run.check records whether a condition passed. Scenarios and Suites covers parameters, checks, and recording more evidence as your tests grow.

First, check that the CLI can discover the definition:

bash
antioch scenario collect
The command imports and validates the scenario on your computer, then shows its name and default parameters. It doesn't start a cloud session.

Check It on Your Session
After the script has finished, run the scenario on the session we already started. Replace SESSION_ID with the ID from session new or session list:

bash
antioch scenario run warehouse_delivery --session SESSION_ID
This saves your source and runs the scenario with its default speed of 0.4 m/s. The command waits for the checks and reports the outcome. If it fails, inspect the recorded position and the failed check before changing the controller or its tolerance.

Run Cases on Antioch's Sessions
We've tried the behavior on our development session. Release it now that the command has finished:

bash
antioch session release
Then run both named cases without choosing a session:

bash
antioch scenario run warehouse_delivery --all-cases
Antioch saves a copy of your source and runs each case on sessions it starts for this work, up to two at a time by default; anything else waits its turn. Each run uses the files you submitted, so later local edits don't change it. These sessions release after five idle minutes.

Choose inputs

speed_mps

slow: 0.25
fast: 0.6
One scenario

warehouse_delivery

Same Python function, run once for each input

Two saved runs

slow: checks, final_x_m
fast: checks, final_x_m
Each run keeps its own inputs and recorded evidence. Both remain available after the session is released.
A scenario runs with its defaults unless you request cases. You can also try a value without editing the file:

bash
antioch scenario run warehouse_delivery --set speed_mps=0.5
Keep the Cases Together in a Suite
A suite groups scenarios and cases so you can run them together with one command. We'll create a suite that runs our warehouse scenario with both the slow and fast cases. In antioch.yaml, replace the generated suites section with this one, keeping the other project settings:

yaml
suites:
  warehouse:
    description: Check stopping position at different speeds
    select:
      - scenarios: [warehouse_delivery]
        all_cases: true
Run it with:

bash
antioch suite run warehouse
The suite groups both cases and their results. As you write more scenarios, add them to the selection so one command checks every behavior you care about. For a longer suite, antioch suite run warehouse --detach returns to your terminal after submission while the runs continue. Scenarios and Suites covers larger selections, parallel runs, and reruns.

Review and Share the Results
Open Scenarios and select a warehouse_delivery run. Under Details, compare speed_mps, the two checks, and the saved final_x_m and final_y_m measurements.

The warehouse delivery run with its speed, checks, and final position.

Open Suites to see the two cases together and their pass rate. The console results guide explains how to inspect saved telemetry, output, and files alongside the checks.

The final-position check tells us where the robot ended; it doesn't prove that it avoided every obstacle along the way. You can extend the scenario with trajectory measurements or contact sensors as your requirements grow.

Share a run's page with a teammate to review the same inputs, checks, and measurements. The results stay available after the session is released, so you can come back to them without starting the simulation again.

We've used one simulation as a script, a scenario, and a suite. Next, connect your coding agent and ask it to add a measurement or another case. When you're ready to build out the scene, Manage Assets covers finding, publishing, and loading models your team can reuse.