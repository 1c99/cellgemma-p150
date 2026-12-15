# patches

No patch files. This package runs tt-metal `18b718f8cc9c9f15ecec754e28489d1dc915dd81` unpatched. One attribute of
`models/demos/gemma4` modules is replaced in-process when the `tt` backend builds the model
(`code/tt_cellgemma/tt/model.py`, `install_overlay`): `substate` in the model and layer modules, so that weights load
lazily from the shards.
