"""Circuits of individual neurons behind a behaviour of a language model, built on Neuron Lens.

A behaviour is found in replies that show it or not on their own, with no system prompt, as LLM judges label them
(natural); the experiments before the judges elicited it with a system prompt and contrasted it with a baseline
(run). Every unit of the model (MLP neurons and attention neurons, the basis Neuron Lens catalogs) is scored by how
far its activation moves between the two, and the ranked units are the circuit: its first k units can be pushed to
turn the behaviour on or off, and read to tell whether the behaviour is there.

model: the units of a loaded model, reading and changing them, prompts and replies.
behaviors: what a behaviour is, and the ones defined so far.
circuit: the ranked units and what is done with them (find, steer, monitor).
elicit: ways to bring a behaviour out with no system prompt, compared on the model as Tinker serves it.
evaluate: whether a circuit controls and detects its behaviour on prompts it was not found on.
export: what the explorer in web/ shows.
judge: LLM judges served by Tinker that tell whether a reply shows a behaviour.
natural: one experiment of the judged recipe from end to end, with no system prompt.
run: one experiment of the earlier recipe from end to end, through a system prompt.
"""
