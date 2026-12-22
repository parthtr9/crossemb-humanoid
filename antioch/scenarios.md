Scenarios and Suites
Write repeatable tests, try them on your session, and scale up with suites

A scenario turns simulation behavior into a test you can repeat. It sets up the scene, runs your robot, and checks the result. Every run saves its inputs, its outcome, and the evidence your code records, so you can compare runs after the session that produced them is gone. A suite groups the scenarios and cases you want to run together.

We'll build on the warehouse_delivery scenario from A Simple Example. First, we'll define its inputs, checks, and the data it saves. Then, we'll run it on a development session, try different inputs, and group runs into a suite. Keep the quickstart's src/warehouse.py file; we'll reuse its robot setup and driving function throughout this guide.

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
Define a Scenario
Replace the warehouse_delivery definition in src/scenarios.py with the version below. It keeps the slow and fast cases and makes the position tolerance a parameter. Keep only one definition with this name.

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
    position_tolerance_m: float = antioch.param(0.15, ge=0.01, le=0.5, description="Maximum distance from the target position in meters"),
) -> None:
    """Check that the robot stops near its target position."""
    world = antioch.world()
    world.stop()
    world.clear()
    final_x, final_y = drive_to_target(speed_mps)
    run.add_results({"final_x_m": final_x, "final_y_m": final_y, "distance_to_target_m": abs(final_x + 1.0)})
    run.check(
        "reached the target position",
        abs(final_x + 1.0) < position_tolerance_m,
        detail=f"Final x: {final_x:.3f} m; target: -1.000 m",
    )
    run.check(
        "finished on the straight path",
        abs(final_y) < 0.2,
        detail=f"Final y: {final_y:.3f} m",
    )
The @antioch.scenario decorator tells Antioch that this function is a scenario. When you submit it with the CLI, Antioch starts Isaac using config and calls the function with the chosen parameters. It also supplies the run object, which you use to save measurements and check the result. You don't need to call start_simulation inside the function. Stopping and clearing the world removes any previous scene, so the function can also run repeatedly in a notebook.

The scenario uses the same SimulationConfig as our script. Keep physics_dt=1 / 60 so the warehouse helper's step count still covers the intended simulated time. Working Interactively explains these settings, and the Isaac Sim guide covers extensions and other startup options.

Define Parameters and Cases
Every parameter after run needs a type and a default. In our example, speed_mps changes how the robot drives, while position_tolerance_m changes what counts as success. antioch.param adds a description and inclusive bounds. Keep the tolerance fixed when comparing controller versions so a looser test doesn't look like an improvement.

A case gives a useful set of inputs a name. The decorator above defines slow and fast with antioch.case; each sets the speed and keeps the default tolerance. You can also add tags to a case to select related tests later. We'll run these cases and try one-off values below.

Supported parameter types are int, float, str, bool, and Literal choices of those types. Antioch discovers scenarios by importing the files listed in scenario_paths in antioch.yaml on your computer. Keep Isaac imports inside functions so discovery works without a local simulator.

Check the Outcome
run.check records a named criterion and keeps going, so one run reports every check rather than stopping at the first failure. Give each check a short detail with the measurement behind it. A run passes when the function returns normally and every check passes.

When the test can't usefully continue, use run.fail("reason") or a Python assert. run.skip("reason") records a skipped run, and any other uncaught exception marks the run errored. A function with no checks passes whenever it returns, so write a check for each behavior you mean to test.

Checking the same criterion again replaces its earlier value, so a later passing sample could hide an earlier failure. To require that a limit held for the whole drive, track the worst value, such as the largest sideways error, and check it once at the end.

Our checks test the robot's final position. They don't prove that it avoided obstacles or stayed on the path throughout the drive. Add checks for those behaviors if your test needs to cover them.

Record What Happened
Checks tell you whether the robot passed. Results and telemetry help you understand why. Our scenario already uses run.add_results to save the final position and distance from the target. These values appear in the run's Details tab and can be compared across runs. Results must be JSON-compatible; convert NumPy scalars and arrays to ordinary Python values first.

Record Measurements over Time
To see how the robot reached its final position, add a logger at the top of src/warehouse.py, after import antioch:

python
logger = antioch.Logger("delivery")
Inside the loop, right after reading x, add:

python
logger.scalar("position_x_m", x)
logger.scalar("distance_to_target_m", abs(-1.0 - x))
When we run the scenario below, these measurements will appear over time in its Telemetry tab. The helper also records in a plain script or notebook inside an antioch.Telemetry scope; scalar logging does nothing when no recording is active.

For a specific image, use antioch.capture_viewport() and pass the returned pixels to logger.image("final_view", pixels) when the return value is not None. You can also log RGB or RGBA images from your sensor's API. Capture only as often as you need to understand the behavior.

Antioch arranges the recorded data in a default Rerun layout. To choose the plots yourself, set a blueprint, which defines the viewer's panels. Add this inside the scenario, before calling drive_to_target:

python
import rerun.blueprint as rrb

run.set_blueprint(rrb.Blueprint(
    rrb.TimeSeriesView(origin="delivery", name="Robot position"),
))
This layout shows the scalar channels under delivery together and is saved with the run. Omit it to let the Rerun viewer lay the recording out itself. You can also pass a shared blueprint to @antioch.scenario(blueprint=...).

You can use the Rerun SDK directly: rr.log(...), rr.set_time(...), and rr.send_blueprint(...) target the active scenario recording. To route explicitly, use recording=run.recording or the native stream's methods. Blueprints are kept exactly as sent; antioch.Logger and run.set_blueprint are optional conveniences.

Save Output Files
For reports or other files you want to keep, attach them to the run. Add this after computing final_x and final_y in the scenario:

python
import json
from pathlib import Path

summary = Path("outputs/delivery-summary.json")
summary.parent.mkdir(parents=True, exist_ok=True)
summary.write_text(json.dumps({"final_x_m": final_x, "final_y_m": final_y}))
run.add_artifact(summary, description="Final robot position after driving")
add_artifact uploads the file while the scenario runs. A run can save up to 512 artifacts, with up to 16 GiB per file. Results, telemetry, and attached files stay available after the session ends. Open the run's Download menu to retrieve the file; Review Scenarios and Suites walks through the console.

Preview and Run a Scenario
Our scenario now has inputs, checks, and saved data. Before allocating compute, use collect to preview the runs it will create:

bash
antioch scenario collect warehouse_delivery --all-cases
This imports your scenario definitions locally and shows the slow and fast cases. It does not start a session. If you released the quickstart session, start another with antioch session new, then use its ID below:

bash
antioch scenario run warehouse_delivery --session SESSION_ID --cases slow
The command saves a copy of your source, installs it when the case starts, and waits for the outcome. Runs on your session execute one at a time. Add --stream to watch in Mission Control. If a run fails, inspect its recorded position and failed check before changing the controller or tolerance.

With no case or parameter flags, a scenario runs once using its default values. Use --cases to choose a saved case, --all-cases for every case, or --set to try other values:

bash
# Run both named cases.
antioch scenario run warehouse_delivery --session SESSION_ID --all-cases

# Try one speed without adding a case to the code.
antioch scenario run warehouse_delivery --session SESSION_ID --set speed_mps=0.5

# Preview three speeds, then run them.
antioch scenario collect warehouse_delivery --set speed_mps=0.25,0.4,0.6
antioch scenario run warehouse_delivery --session SESSION_ID --set speed_mps=0.25,0.4,0.6
Each comma-separated value creates a separate run. If you vary several parameters, Antioch runs every combination. Use collect with the same flags to check the selection before running it.

Call from Python
In a session notebook, you can call the same scenario directly. Start Isaac once, then pass your parameters; Antioch supplies run and saves each call's results:

python
import antioch
from scenarios import warehouse_delivery

antioch.start_simulation(antioch.SimulationConfig(physics_dt=1 / 60))
results = warehouse_delivery(speed_mps=0.5)
The call runs in your notebook process rather than the session's scenario queue. Keep the definition in its .py file so its source is saved with the run. Direct calls outside a session are refused.

Define a Suite
Once you've checked the individual cases, put them in a suite so you can run them together with one command. The quickstart added this warehouse suite to antioch.yaml. If your project doesn't have it yet, add it under suites:

yaml
suites:
  warehouse:
    description: Check stopping position at different speeds
    select:
      - scenarios: [warehouse_delivery]
        all_cases: true
Scenario + cases

One warehouse robot simulation, checked at slow and fast speeds

Suite

The warehouse suite selects scenarios and cases to run together

Submit

Antioch saves your source and runs the selected cases. Choose an existing session, or let Antioch start sessions and run cases in parallel.

Follow

The command waits for results. Add --detach to get your terminal back while the runs continue, then review their results in the console or CLI.

Each case has its own result. The suite keeps those results together so you can review the whole evaluation.
Each entry under select chooses runs by scenario name, tags, cases, or parameter values. All conditions in an entry must match. If you add several entries, Antioch combines their matches and removes duplicates. To include future warehouse tests, replace scenarios: [warehouse_delivery] with tags: [warehouse].

Preview the suite, then run it on your session:

bash
antioch suite collect warehouse
antioch suite run warehouse --session SESSION_ID
A suite run records the group as a whole and gives each scenario its own run. On your session, the scenarios run one at a time. To use different parameter values, update the suite's selectors or the cases they select.

You can give a run an optional name to make it easier to recognize in the console:

bash
antioch suite run warehouse --run-name "Faster grasp controller"
In Python, use client.suite.run("warehouse", run_name="Faster grasp controller"). The name labels this run; the suite stays warehouse. It appears in the run history, run details, and comparison charts. Runs without a name display their submission date instead, including runs you've already saved. Use a single line of up to 120 characters. Names can repeat; every run keeps its unique ID for CLI and SDK commands.

Scale Up with Background Runs
We've now run the suite on our development session. To run its cases in parallel, let Antioch start and manage sessions for them by leaving out --session. If you're finished with your development session, release it first with antioch session release SESSION_ID to free its capacity:

bash
antioch suite run warehouse
Antioch saves a copy of your source, builds or reuses the service images, and runs up to two of the suite's scenarios at once while the rest wait. Add --parallel 4 to run up to four, still within your session limit. These sessions count toward that limit. Antioch reuses them for more runs and releases them after five idle minutes. It never stops one of your sessions to make room.

The command waits and reports each outcome. Add --detach to get your prompt back once the runs are submitted; they continue without your terminal. scenario run works the same way.

Every run uses the source you submitted, including runs on a session you select. Later local edits don't change queued runs. A selected session keeps its original images, so a dependency change needs a new session; runs without --session build from your current configuration.

If needed, add --timeout 30m to allow each scenario more time to run, or --queue-timeout 2h to allow more time waiting for capacity. The default execution limit is 15 minutes, including Isaac startup, and the default queue limit is one hour.

Follow Progress and Results
Open Suites and choose warehouse to see its progress, pass rate, and individual runs. Repeated suite runs share one history, so you can compare the cases after a code change.

The Suites page groups evaluations and shows each suite's run history and pass rate.

From a terminal, list the suite's runs and follow one by its ID:

bash
antioch suite list --suite warehouse
antioch suite show SUITE_RUN_ID --follow
For individual runs, use antioch scenario show SCENARIO_RUN_ID or antioch scenario logs SCENARIO_RUN_ID. Add --verbose to a run command for process output, or --json for machine-readable progress.

To repeat saved work, use antioch suite rerun SUITE_RUN_ID. To test local code changes, submit a new suite run instead. To stop unfinished work, use antioch suite cancel SUITE_RUN_ID; finished results remain available. The same commands work under antioch scenario for individual runs. Pressing Ctrl-C only closes the terminal's progress display, so use cancel when you want the runs to stop.

To run these checks automatically after a code change, follow Integrating into CI.

Review Scenarios and Suites
Inspect outcomes, telemetry, logs, and files saved by each run.