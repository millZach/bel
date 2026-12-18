# Which fruit fly can you train?

**[FlyControl](https://github.com/THU-NeuroML/FlyControl) is the closest match for a humanoid.** It keeps fly wiring fixed and trains sensory and motor interfaces for each body. The [simulated Cassie biped experiment](https://thu-neuroml.github.io/FlyControl/) measured time standing at [zero commanded speed](https://huggingface.co/UncleStrawberryBear/FlyControl-models). It left walking and recovery after a fall untested. The authors publish [training code](https://github.com/THU-NeuroML/FlyControl/blob/main/scripts/06_cassie.py) and [checkpoints](https://huggingface.co/UncleStrawberryBear/FlyControl-models). Their [validation of the public Cassie code](https://github.com/THU-NeuroML/FlyControl/blob/main/docs/validation.md) covers short runs only.

## Clues from the demo

- **Banana and grooming.** [Eon Systems](https://eon.systems/updates/embodied-brain-emulation) hand-mapped selected signals from a simulated brain to existing NeuroMechFly controllers. Brain learning was largely absent. [Eon's fly-brain](https://github.com/eonsystemspbc/fly-brain) lets you stimulate or silence neurons and measure spikes. I found no complete banana demo in [Eon's public repositories](https://github.com/orgs/eonsystemspbc/repositories).
- **“Train a fly” button.** [FlyBrain](https://github.com/HEREISCB/flybrain#train-a-fly) trains a small output layer to jump over cacti while the brain stays fixed. [nfly](https://github.com/zhengxuyu/nfly) also permits tuning connection gains and neuron parameters, though its successful Pong example used supervised training of the output layer.
- **Obstacle avoidance.** [FlyGym](https://github.com/NeLy-EPFL/flygym) provides the NeuroMechFly simulator. [Reinforcement learning taught a network to steer using sight and smell](https://www.epfl.ch/labs/ramdya-lab/wp-content/uploads/2024/08/NMF2_postprint.pdf#page=9). A separate controller coordinated the legs.
- **Walking, turning and flying.** [FlyGM](https://arxiv.org/html/2602.17997v1) trained a network shaped by fly wiring through imitation, then reinforcement learning. The [lab page](https://lnsgroup.cc/research/FlyGM/) shows demos and still lists code as forthcoming.

**What was scanned?** [FlyWire's 2024 wiring diagram](https://pmc.ncbi.nlm.nih.gov/articles/PMC11446842/) traces 139,255 neurons in an adult female fly's brain. The [MaleCNS map](https://research.google/blog/a-connectomics-milestone-mapping-the-complete-male-fruit-fly-brain/) used by [FlyBrain](https://github.com/HEREISCB/flybrain) includes the male fly's ventral nerve cord. The simulator supplies neuron dynamics and motor control.

## Recommendation for the 21-axis humanoid

Keep the walker as a baseline. Train a small recovery controller on torso tilt, joint state and foot contact. Compare any fly-based design with a conventional network and shuffled wiring under equal training budgets. On identical unseen pushes, score **staying upright** separately from **rising and resuming walking without a reset**.
