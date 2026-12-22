How Antioch Works
Understand projects, services, sessions, and scenarios

Antioch runs your simulation code on cloud compute while you work in your local editor. Your code, dependencies, and configuration stay in your project and Antioch handles building the environment, allocating the cloud resources, running the simulations, and storing telemetry and outputs for you and your team. Let's walk through the core Antioch principles that enable this.

Projects, Services, and Sessions
A project is a directory that holds your simulation: the simulation code you run, the dependencies it needs, and the tests you want to repeat. An antioch.yaml file at its root defines the project's services, tells Antioch where to find scenarios, and groups those scenarios into suites. Because the project is an ordinary directory, you can keep it in Git next to your robot software.

A service is a container defined in antioch.yaml. It can run the simulator or software that runs alongside it. Our example needs one service, sim, whose image includes Isaac Sim and the Python SDK. A larger project might add services for perception or navigation, each with its own image and dependencies; Configure Your Project shows how to connect them.

A session is one running copy of your project's services on cloud compute. The services start together and can reach one another. Once the session is ready, you can run scripts, open a shell inside a service, or use a notebook, and you can keep reusing it as you develop.

Local project

pyproject.toml
antioch.yaml
Dockerfile
src/main.py
src/warehouse.py
src/scenarios.py
Build and sync
Session

Your services on cloud compute

sim
Isaac and simulation code
controller
Optional robot controller
Start with one simulator service. Add other containers when your simulation needs them. Each session runs its own copy of those services.
In the example, Isaac Sim creates the warehouse, simulates the robot's movement, and renders the scene. Antioch provides the cloud environment and the tools to run that code and watch it from your browser.

Follow the Session Lifecycle
Antioch builds your service images and starts the services in a session. You can then run and update your code in that session, and release it when you're finished. Let's walk through each stage.

Build

Build or reuse service images

Start

Allocate compute and start services

Run / Sync

Run code, sync edits, and repeat

Release

Stop services and free compute

Reuse the same session after editing your Python files. Start a new session when you change its images, dependencies, or service configuration.
Build. Antioch uploads the files needed to build your service images, then builds those images in the cloud. Your team can reuse the images, and Antioch skips the build when nothing has changed.
Start. Antioch allocates compute and starts the services together. antioch session new builds and starts the session environment for you, then prints the session's ID when it's ready.
Run and sync. Run scripts, shells, notebooks, and scenarios. Interactive commands copy your local edits to the session and keep syncing while attached. Scenarios run a saved copy of the source you submit. Add --stream to the command to watch the simulation in Mission Control.
Release. When you're finished, antioch session release stops the services and frees the compute. Saved scenario results remain available.
By default, Antioch releases a session you started after 15 minutes without active work. You can set a different idle window when starting it. Running commands, scenario runs, executing notebook cells, and a browser or agent connected to JupyterLab keep the session active. An idle kernel alone does not, and neither does watching a stream or leaving the console open. The interactive guide explains how to check what is keeping a session active. Save any files you need from the session before releasing it.

Reuse a Session or Start Another
When you edit your Python code, keep using the same session and rerun your script. If you have one running session that you started in the current project, commands use it automatically. If you've started several, choose one with --session SESSION_ID; antioch session list shows their IDs.

session new always adds a session; it never replaces one. After changing the Dockerfile, dependencies, or services, start a new session and release the old one when you're done with it. The interactive guide covers sync, notebooks, and saving files before release.

From a Script to Repeatable Scenarios
While developing, you might run a script and watch the robot move. Once the behavior looks right, you can turn it into a scenario: a parameterized 3D integration test. Your code sets up the environment, loads the robot and its software, steps the simulation, and checks what happened.

In Python, a scenario is a function decorated with @antioch.scenario. Its parameters let you vary the test without rewriting it, and its checks decide whether each run passes. In our warehouse example, we'll drive a robot toward a target position. The scenario will let us try different speeds and check that the robot stops near that position and on the straight path.

Each time you execute a scenario, Antioch saves a run with its inputs, outcome, checks, and any data your code records. You can review the run after its session is released. A case is a named set of inputs, such as a slow speed or a faster one. A suite groups scenarios and cases so you can run them together.

Develop interactively

Try code and inspect what happens.

Python script

Run a project Python file

antioch service exec -- python src/main.py

Jupyter

Explore a simulation cell by cell

antioch jupyter lab

Run scenarios

Keep results to review later.

Scenario

Run a scenario with inputs and checks

antioch scenario run warehouse_delivery

Suite

Run a group of scenarios

antioch suite run warehouse

Start a session for scripts and notebooks. Scenarios and suites can use that session or let Antioch start sessions for them. Each run saves its inputs and results.
You can run a scenario in two places:

On your session: pass --session SESSION_ID while you're developing. Antioch saves your source and runs scenarios there one at a time. Your session stays available afterwards.
On sessions Antioch starts: leave out --session. Antioch saves a copy of your source, builds the environment if needed, and runs up to two scenarios at once by default. It reuses these sessions for more runs and releases them after five idle minutes. Your own sessions are left alone.
Scenario and suite commands wait for results by default. Add --detach to get your terminal back once the runs are submitted; they keep running, and you can follow them in the console. Scenarios and Suites covers writing checks, selecting cases, running in parallel, and repeating saved runs.

Watch Runs and Review Results
When a simulation is streaming, Mission Control shows it live. Add --stream when running a script, scenario, or suite to watch it there. Without the flag, the simulation runs without a livestream. A ready session alone doesn't produce a picture: your code must be running and rendering the scene. Watching Simulation Streams shows how to select a session and use the viewer.

After a scenario finishes, Scenarios keeps its inputs, checks, and any results or files your code saved. Suites brings related runs together so you can compare cases and spot failures. The console guide explains those views, and you can also track session usage across your team's projects.

Put It into Practice
A Simple Example puts these pieces together: start a session, drive the warehouse robot, turn that script into a scenario, and compare two speeds in a suite. From there, you can bring in your own assets or ask a coding agent to extend the example.

