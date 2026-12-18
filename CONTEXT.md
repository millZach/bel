# Bel vocabulary

- **Bel** is the simulated humanoid. *First Light* is the film that supplied his appearance.
- A **world** is an independent physics simulation. An **attempt** starts with one placement in a world. A completed training attempt is an **episode**. The last recording in each world can be partial.
- A **decision** produces 21 servo requests for the next four solver steps. A **training update** uses a batch of decisions from many worlds.
- An **actor** maps current observations to actions. The **critic** estimates returns during training. A **checkpoint** captures learned parameters at an update.
- A **take** is a saved motion trace. A **replay** repeats a take from its initial conditions and recorded setpoints. A **retest** runs the controller again under stated conditions.
- The **stride** collision model is the basic body. **Outer** includes chest and helmet hulls. **Landing** keeps the outer body and changes contact prediction and support detection. **Course** adds terrain. The **fitted suit** is the visual rig driven by saved transforms.
- A **recovery** must meet the relevant test. An upright flag in a training frame alone does not establish a successful return to walking.
