Install and Sign In
Install the CLI and SDK and connect your account

Let's set up a local Python project for the warehouse simulation. We'll install Antioch's command-line tool (CLI), which starts sessions and runs code, and its Python SDK, which our scripts and scenarios use. Then we'll sign in so you can use your organization's cloud compute and share results with your team. You don't need Isaac Sim or a GPU on your computer.

Install uv
We'll use uv to manage Python and the project's dependencies throughout this guide. If you already use venv, pip, or Conda, those work too; just use a Python 3.12 environment. If uv is already installed, you can skip this step.

bash



curl -LsSf https://astral.sh/uv/install.sh | sh
After installing, open a new terminal so it can find the uv command.

Create a Python Project
Let's give the simulation its own directory and Python environment. Create a project called warehouse-sim with Python 3.12:

bash
uv init --bare --python ">=3.12,<3.13" warehouse-sim
uv --directory warehouse-sim python pin 3.12
cd warehouse-sim
This creates a pyproject.toml for your Python dependencies, and the simulation code and tests will live in this directory too. Later, in A Simple Example, antioch init adds the antioch.yaml file that turns this directory into an Antioch project. Configure Your Project explains its settings when you're ready to change them.

Install Antioch
The quickstart uses Isaac Sim 6.0.1 as its simulation engine. Install Antioch with its Isaac Sim support:

bash
uv add --compile-bytecode "antioch-sim[isaac-sim]>=0.5.0"
This installs the CLI, the Python SDK, and Isaac Sim type definitions so your editor can check engine code. It doesn't install the simulator itself. uv creates the .venv environment and records the dependencies in pyproject.toml and uv.lock.

Activate the Environment
Let's activate the environment so your terminal uses this project's Antioch installation, then check that the command works:

bash



source .venv/bin/activate
antioch --version
You can also run commands without activating the environment: prefix them with uv run, as in uv run antioch --version. If PowerShell refuses to run Activate.ps1, run Set-ExecutionPolicy -Scope CurrentUser RemoteSigned once, or keep using uv run.

Sign In to Antioch
From the project directory, run:

bash
antioch auth login
antioch auth whoami
The login command opens your browser and shows a confirmation code. Check the code and approve the request. If the browser does not open, follow the link printed in your terminal. Once you're signed in, whoami shows your account and active organization, where you'll share projects and saved runs with your team. If you belong to several organizations, use antioch auth switch to choose one. Your login carries across projects on this computer.

You're ready to continue to How Antioch Works, where we'll introduce the projects, services, and sessions used in the example. The upgrade instructions below are for an existing installation; you can skip them if you just installed Antioch.

Upgrade the SDK
To upgrade an existing project to the latest SDK, run:

bash
uv add --upgrade-package antioch-sim --compile-bytecode "antioch-sim[isaac-sim]"
antioch --version
An untagged antioch-engine image follows the new release; if your Dockerfile pins a tag, update it to the same release. Existing sessions keep their original images, so start a new session and release the old one to use the update. Run antioch setup again if you've installed the agent plugin. For additional Python dependencies, see Build a Custom Simulation Image.

