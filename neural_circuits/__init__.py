"""Circuits of individual neurons behind a behaviour of a language model, built on Neuron Lens.

A behaviour is elicited by a system prompt and contrasted with a baseline. Every unit of the model (MLP neurons and
attention neurons, the basis Neuron Lens catalogs) is scored by how far its activation moves between the two, and
the ranked units are the circuit: its first k units can be pushed to turn the behaviour on or off, and read to
tell whether the behaviour is there.

model: the units of a loaded model, reading and changing them, prompts and replies.
behaviors: what a behaviour is, and the ones defined so far.
circuit: the ranked units and what is done with them (find, steer, monitor).
evaluate: whether a circuit controls and detects its behaviour on prompts it was not found on.
export: what the explorer in web/ shows.
run: one experiment from end to end.
"""
