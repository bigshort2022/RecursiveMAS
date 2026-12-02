# RecursiveMAS

RecursiveMAS is a multi-agent system in which heterogeneous LLM agents collaborate by exchanging latent states across repeated recursion rounds instead of text. This glossary covers the system and the guided workflow for training and evaluating it.

## System

**Agent**:
One LLM in the system, made up of a frozen Backbone plus its Inner Link, and playing exactly one Role.
_Avoid_: model (when meaning the agent), module

**Role**:
The responsibility an Agent has within a Collaboration Style, such as planner, critic or solver in Sequential, or expert or learner in Distillation.
_Avoid_: mas_role, agent name

**Critic**:
The middle Role in Sequential, which reviews the planner's latent state and refines it before passing it to the solver.
_Avoid_: Refiner (the training scripts' name for the same Role)

**Backbone**:
The pretrained base LLM underneath an Agent; it stays frozen in all training.
_Avoid_: base model, model_name_or_path

**Collaboration Style**:
The way Agents are organized and pass latent state to each other: Sequential, Mixture, Distillation or Deliberation.
_Avoid_: mas_design, family, pattern, shape, "hie"

**Style Variant**:
A Collaboration Style paired with a fixed set of Backbones; it is the unit a user selects. There are five: Sequential-Light, Sequential-Scaled, Mixture, Distillation, Deliberation.
_Avoid_: style (when meaning the variant), configuration

**Recursion Round**:
One full pass of latent state through every Agent in the system, ending with feedback to the first Agent.
_Avoid_: iteration, step

## RecursiveLink

**RecursiveLink**:
A small trainable module that maps latent states into the space where an Agent can consume them. There are exactly two kinds: Inner Link and Outer Link.
_Avoid_: adapter, aligner (except when quoting CLI flags)

**Inner Link**:
A RecursiveLink belonging to one Agent that feeds the Agent's own latent output back as its input.
_Avoid_: inner adapter, ln_res_adapter, inner aligner

**Outer Link**:
A RecursiveLink that carries latent state from one Agent to another, between Agents.
_Avoid_: outer adapter, outerlinks

## Training

**Inner Loop**:
The first training phase: it trains one Agent's Inner Link on that Role's data, once per Role.
_Avoid_: stage 1, warm start

**Outer Loop**:
The second training phase: with every Inner Link frozen, it trains all Outer Links together through Recursion Rounds.
_Avoid_: stage 2, system training

**Reference Checkpoint**:
A released, pretrained set of Agents and Outer Links for one Style Variant, published under the RecursiveMAS Hugging Face organization. It serves as a plug-and-play starting point, not as a reproduction of the paper's task-specific results.
_Avoid_: pretrained model, release

**Baseline**:
The evaluation result of a Reference Checkpoint for the chosen Style Variant, recorded before training on the same Backend and settings as the Evaluation, so the two are directly comparable.
_Avoid_: reference score, target

## Evaluation

**Evaluation Set**:
A fixed, versioned collection of questions with known answers, used to score both the Baseline and the Evaluation. Each Evaluation Set is reported separately.
_Avoid_: benchmark, dataset (reserve for training data), downstream task

**Itô Set**:
An Evaluation Set of Itô calculus problems generated from templates, each with a numeric answer verified both exactly and by Monte Carlo simulation.
_Avoid_: stochastic benchmark, Ito dataset

## Execution

**Backend**:
The numerical runtime that executes the system. The PyTorch reference supports every Style Variant and training; the MLX preview supports only Sequential-Light inference.
_Avoid_: engine, device

**Bundle**:
The hash-verified local set of Backbones and converted RecursiveLinks that the MLX Backend runs. A Bundle is immutable once verified.
_Avoid_: checkpoint (on the MLX side), model folder

**Workstation**:
The machine the guide runs on, which holds the user's progress; it never trains or evaluates models itself.
_Avoid_: local machine, client

**Inference Host**:
The Apple Silicon machine that runs MLX inference for the Smoke, Baseline and Evaluation Steps.
_Avoid_: Mac, mini (except as the concrete host name)

**GPU Host**:
A rented or owned CUDA machine that runs the Inner Loop and Outer Loop Steps.
_Avoid_: cloud box, server, pod

## Guided Workflow

**Step**:
One unit of the guided workflow (Preflight, Smoke, Baseline, Inner Loop per Role, Outer Loop, Evaluation). Each Step runs on a single Backend and counts as complete only when the files it is expected to produce are present and consistent.
_Avoid_: stage, phase, task

**Receipt**:
The record a Step's verification produces: the Step's output files with their hashes, plus the hashes of the inputs it consumed. A later Step whose inputs no longer match an earlier Receipt is stale.
_Avoid_: log, proof, report

## Compute

**Offer**:
A GPU configuration (GPU model, count, VRAM) that one cloud provider rents at a stated hourly price.
_Avoid_: instance, listing, SKU

**Quote**:
The cheapest Offers that meet one step's hardware requirement, each with an estimated total cost for that step. A Quote is information only and never rents anything.
_Avoid_: estimate, bid, booking

**Compute Profile**:
The measured peak VRAM and time per training sample of one Step for one Style Variant on a named GPU model. It is the hardware requirement a Quote is built from.
_Avoid_: requirements, estimate, spec
