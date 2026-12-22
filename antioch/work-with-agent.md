Work with Agents
Build and test simulations with your coding agent

In the previous section, we built a warehouse simulation and a suite that checks the robot at two speeds. Let's give your coding agent the tools to extend the example and review the results with you. Antioch's plugin for Claude Code and Codex gives the agent simulation documentation, guidance for the CLI and SDK, and access to Python notebooks running in your sessions. The agent can edit your local project, run the simulation, and inspect the saved results.

Install the Plugin
Make sure Claude Code or Codex is available from your terminal. From the warehouse-sim project, with its Python environment active, run:

bash
antioch setup
Setup installs the plugin for each supported agent it finds and checks your sign-in and documentation search connection. Follow any next steps it prints, or add --dry-run to preview the changes. Run setup again after an SDK upgrade to keep the plugin up to date.

Start from Your Project
Launch your agent from the same terminal so it can find the project's Antioch environment. For Claude Code:

bash
claude
Use codex instead if that's your preferred agent. If it was already open during setup, restart it to load the plugin.

The plugin includes Antioch Research, which lets the agent search simulation documentation and source code. To check that it can find the engine version used in this project, ask:

Use Antioch Research to call research_versions and confirm that Isaac Sim 6.0.1 documentation is available. Use that version for this project.

The plugin repository has troubleshooting and removal instructions.

Research the Simulation Stack
Give the agent a concrete question about the version you're using. For example, our current scenario only checks the robot's final position. We could add a camera to record what the robot sees as it moves:

Look up the Isaac Sim 6.0.1 API for adding a camera to our Nova Carter and reading RGB images. Check the required imports and extensions before proposing a change to src/warehouse.py.

Give the agent the engine version and the file you're working on, so it can find the right API and propose a change you can review. Here, we'd check where the camera sits and what it captures before adding it to the scenario. The Antioch Research guide lists every library and version the agent can search and shows how to check that your agent is connected.

Extend the Example
Start with a small change whose result you can inspect:

Add a medium case to warehouse_delivery with speed_mps=0.4. Keep the existing cases and checks. Collect the warehouse suite to verify its selection, then run it once on sessions Antioch starts. Show me the code changes, each case's final position, and links to the saved runs.

The agent should follow the same progression you did: edit, collect, run, and review. Scenario runs use a saved copy of your source, and interactive commands sync the files automatically, so neither needs a separate sync step. The scenario guide shows how to define cases and record measurements as you extend your tests.

Review the Work
Review the code changes, then open the saved runs to check the measurements and whether each case passed. If a check fails, have the agent inspect that run before changing the simulation. Keep the goal and the number of runs bounded, especially when exploring sensors or larger scenes.

If you started a session for interactive work, stop its commands and release it when you're done. Sessions Antioch starts for scenarios release automatically. Your saved results remain available to you, your teammates, and your agent.

A Simple Example