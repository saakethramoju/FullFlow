@AGENTS.md

# The Claude Folder

This repository is in a folder called `Claude`, `Documents\Claude` on the owner's computer, with the other projects below beside it. All of them can be used. Do not ask for access to them, and do not wait to be told about them again. If one is not there, say so and go on without it.

**The focus is `FullFlow`, on its `performance` branch,** unless the prompt says otherwise. "Do the next item" means: read `AGENTS.md` and `context/NEXT_STEPS.md`, and do the first item in the table that is not marked done.

## What Is There

| Folder | What it is | How to use it |
| --- | --- | --- |
| `FullFlow` | The package that is worked on | Branch `performance`. 5.0.1 is on `main` |
| `FullFlow/examples` | FullFlow's own examples | The first thing to measure on. All of them must keep working |
| `fullflow-offline` | The wheels for this computer, which has no internet | Look here for a package before asking for one |
| `spaceshot` | The 6DOF rocket package that is built on FullFlow | Two branches. See below |
| `Elytra` | A rocket: its flight, solved with its fluid system | Two branches. See below |
| `Vespula` | A rocket: `Vespula_Prop_System.py` is its fluid system, a transient with bang-bang valves and an abort | The flight itself is flown by RocketPy and not by FullFlow |
| `Raptor` | `raptor.py`, a full-flow staged-combustion engine | One large steady solve, with maps and property packages |
| `TankFill` | `LOXFill.py`, filling a tank with liquid oxygen | A transient that calls property packages at every step |

## spaceshot

The package that was called FullDOF. The name is `spaceshot`, all lowercase, everywhere: the repository, `pip3 install spaceshot` and `import spaceshot`. If there is still a folder called `FullDOF`, it is the old copy: do not use it.

| Branch | What it is | FullFlow |
| --- | --- | --- |
| `package` | The package itself, which `Elytra` uses | 6.0.0 only |
| `main` | The older flight of Elytra, with its own flight code. Run `Flight.py`. It was `main` of `Elytra` before | 5.0.1 and 6.0.0, so this is the one to compare the two with |

## Elytra

| Branch | What it is | FullFlow |
| --- | --- | --- |
| `main` | The rocket built on `spaceshot`. Run `Flight.py`, or `Dispersion.py` for a Monte Carlo | 6.0.0 only. Compare it with the FullFlow commit before the change |
| `rocketpy` | A solid and a liquid rocket flown by `spaceshot` and by RocketPy. Run `Validation.py`, `Staging.py` and `Dispersion.py`. Its README has the distances to expect | 6.0.0 only, and it needs RocketPy. It is made for the package as it was at commit `7e322c9` of `spaceshot`, so use a copy of that commit for it |

`main` of `Elytra` and `package` of `spaceshot` change together. If `Elytra` cannot import a name from `spaceshot`, one of the two copies is older than the other: tell the owner, and do not mend it.

`main` flies without `accuracy`. Set `ACCURACY = 1e-5` in the `CONFIGURATION.py` of your copy to fly with it. With that, located switches and a start from rest, it shows most of what is still slow. Measure both.

## Rules

- **Change only `FullFlow`.** Everything else is read-only. Work on a copy outside of the folder, made with `git archive` or `git worktree`, and leave the branch that is checked out as it is.
- **FullFlow is public.** This file is the only one that names the other projects. Never write their names, code, data or results anywhere else in it: not in its code, tests, notes or commit messages. There, each one is "a private vehicle model" or "a private engine model", with only speedups and relative differences. Give the owner the details in the chat.
- FullFlow must get faster for every kind of model. These projects are for testing it, not for tailoring it.
- At the end of a core item, run the projects that the change could touch: steady solves on `Raptor`, transients on `Vespula`, `TankFill`, `Elytra` and `main` of `spaceshot`. Say which ones ran and which ones could not, and why.
- If a wheel is missing, ask for it by its exact file name.
