Configure Your Project
Define services, builds, and file sync

Every Antioch project has an antioch.yaml file at its root. It names the project, defines the services to start in a session, and tells Antioch where to find scenarios and how to group them into suites. The file generated in the quickstart already runs the warehouse example. Here, we'll look at how to add dependencies, connect another service, and choose compute resources as your simulation grows.

Your Python files define the simulation behavior. The Dockerfile defines the software installed in a service image, and antioch.yaml defines how to build that image and run the service. Antioch copies your Python files into the running session separately, so changing simulation code doesn't require rebuilding the image.

Start with One Service
Open the antioch.yaml created by antioch init. Its sim service runs Isaac Sim 6.0.1 from the generated Dockerfile. Keep the project ID that init gave you; the one below is only an example.

yaml
schema_version: 6
id: warehouse-sim-0123456789abcdef
name: warehouse-sim
scenario_paths: ["src/scenarios.py"]

services:
  sim:
    build:
      context: .
      dockerfile: Dockerfile
    resources:
      gpu: rtx-pro-6000
    sync:
      - source: .
        target: /workspace/project
build tells Antioch which Dockerfile and build directory to use. sync tells it which local files to copy into the service; here, the whole project goes to /workspace/project, where commands run. scenario_paths lists the Python files or directories Antioch searches for scenario definitions.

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
The generated project calls its simulator service sim; you can choose another name. When a project has one engine service, Antioch uses it automatically. With several, pick one with --service NAME for scripts and notebooks, or service="NAME" on a scenario's decorator.

The format is inspired by Compose but isn't a Compose file. Antioch validates it when you use the project and rejects fields it doesn't support.

Build a Custom Simulation Image
Suppose the robot's controller needs another Python library. Add it to your project's dependencies, then install those dependencies in the service image. Keep the generated, versioned FROM line so the engine matches your SDK installation.

For a project using uv.lock, add these lines to the generated Dockerfile:

dockerfile
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project --output-file /tmp/requirements.txt \
    && uv pip install --system --no-cache --requirements /tmp/requirements.txt
The generated .dockerignore keeps every file out of the build unless you include it explicitly. Add the files the Dockerfile copies:

text
*
!pyproject.toml
!uv.lock
Your source files can stay out of the image because sync delivers them to the session. After changing a dependency or the Dockerfile, run antioch session new to build and start a fresh environment. Existing sessions keep their original images, so release the old one when you're done with it. An untagged engine image follows your SDK, so upgrading the SDK updates it in your next session.

Build uploads are limited to 512 MiB and 20,000 entries. .dockerignore filters this upload; .venv, .git, and Python caches are excluded automatically. .gitignore alone doesn't exclude files from a build upload.

Use a Published Simulation Image
If the engine image already has everything you need, replace build with image:

yaml
services:
  sim:
    image: antioch-engine/isaac-sim-6.0.1
    sync:
      - source: .
        target: /workspace/project
A service has either image or build, never both. An untagged Antioch engine image uses the release that matches your SDK. Keep the sync mapping, since the engine image doesn't contain your warehouse code; a service without one uses only the files in its image.

Keep an Interactive Session Current
A sync mapping copies a source, resolved relative to your project, to a target at or below /workspace/project. The source can also be outside the project, such as ../robot_src. The quickstart copies the whole project. To copy only your source directory and leave out its fixtures, use:

yaml
sync:
  - source: src
    target: /workspace/project/src
    exclude: ["fixtures/**"]
service exec, service shell, and jupyter lab copy your changes before they start and keep syncing while they're attached. Files ignored by .gitignore, the mapping's exclude patterns, and Antioch's built-in exclusions (virtual environments, caches, and outputs/) stay local. .dockerignore affects image builds, not sync.

Your local files overwrite their copies in the session. Files created only in the session are left alone. Copying a file does not reload an imported Python module or rebuild an image, so rerun a script after changing it.

For services with a configured startup command, antioch service restart syncs your edits and restarts those commands. It restarts every active service unless you choose one with --service. Only services with a sync mapping receive your edits. Changes to an image or service configuration still need a new session.

Add a Supporting Service
Our warehouse robot's controller currently runs inside the simulator process. If you move navigation into its own container, add a service beside sim. This example assumes your controller image starts an HTTP server on port 8080, has a /health endpoint, and includes curl:

yaml
services:
  sim:
    build:
      context: .
      dockerfile: Dockerfile
    sync:
      - source: .
        target: /workspace/project
    depends_on:
      controller:
        condition: service_healthy

  controller:
    image: registry.example.com/robot/controller:release
    environment:
      LOG_LEVEL: info
    healthcheck:
      test: ["CMD", "curl", "--fail", "http://localhost:8080/health"]
      interval: 10s
      timeout: 3s
      start_period: 30s
      retries: 3
    ports:
      - name: control
        port: 8080
        direction: client-to-service
Replace registry.example.com/robot/controller:release with your controller image. depends_on tells Antioch to wait for the controller's health check to pass before starting sim. Use service_started when no health check is needed, or service_completed_successfully for a setup task that must finish first. Dependencies can't form a cycle and must be present in the session.

The simulator reaches the controller at controller:8080. To reach its named control port from a tool on your computer, run:

bash
antioch service ports --bind controller.control=127.0.0.1:8080 --serve
Keep that command running while you use the local port. For an image in a private registry, sign in with antioch auth registry login HOST before starting the session.

Environment values are saved with shared run history. Keep credentials out of YAML, source, and images. Antioch removes values with credential-like names before upload and warns you; those values won't reach the service.

Set Resources and Optional Services
The services in a session share its compute. An engine service requests its recommended GPU class by default; the first example states the RTX PRO 6000 explicitly. Declare gpu on the service that needs it. All GPU requests in one session must use the same class.

For a CPU-only controller, you can add CPU and memory limits under that service:

yaml
resources:
  cpu: 2
  memory: 4Gi
These values both reserve and cap the service's resources; leave them unset when you don't need a limit.

Optional services can declare profiles, such as profiles: [tools], and start only when you include that profile with antioch session new --profile tools. Services without profiles always start. A required dependency must be active too, so don't put the controller above behind an optional profile while sim always depends on it.

Define Suites
A suite groups scenarios you want to run together. Suites are defined under suites in antioch.yaml, alongside services. The quickstart added this warehouse suite to run every named case of warehouse_delivery:

yaml
suites:
  warehouse:
    select:
      - scenarios: [warehouse_delivery]
        all_cases: true
Run it with antioch suite run warehouse. Scenarios and Suites explains how to write the scenario and define its cases.

With the project configured, Working Interactively walks through the everyday loop on a session: run, watch, edit, and run again.

