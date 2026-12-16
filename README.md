<div align="center">
  <p>
    <a href="https://github.com/telekinesis-ai">
      <img width="100%" src="telekinesis_banner.png" />
    </a>
  </p>

  <p align="center">
    <a href="https://pypi.org/project/telekinesis-ai/">
      <img src="https://img.shields.io/pypi/v/telekinesis-ai" />
    </a>
    <a href="https://pypi.org/project/telekinesis-ai/">
      <img src="https://img.shields.io/pypi/pyversions/telekinesis-ai" />
    </a>
    <a href="https://pypi.org/project/telekinesis-ai/">
      <img src="https://img.shields.io/pypi/l/telekinesis-ai" />
    </a>
    <a href="https://docs.telekinesis.ai">
      <img src="https://img.shields.io/badge/docs-telekinesis.ai-blue" />
    </a>
  </p>

  <p>
    <a href="https://docs.telekinesis.ai/">Telekinesis Docs</a>
    &nbsp;•&nbsp;
    <a href="https://discord.gg/S5v8bYAnc6">Discord</a>
    &nbsp;•&nbsp;
    <a href="https://www.linkedin.com/company/telekinesis-ai/">LinkedIn</a>
    &nbsp;•&nbsp;
    <a href="https://x.com/telekinesis_ai">X</a>
    &nbsp;•&nbsp;
    <a href="https://telekinesis.ai/">Website</a>

</p>
</div>

# Telekinesis Agentic OS

Telekinesis is the Agentic OS for general-purpose robots. It provides a unified Python library that brings the entire Physical AI stack together: Vision-Language-Action models, World Models, perception, planning, hardware interfaces, and more.

This repository contains standalone, chainable Python examples of those Skills. Full documentation: [docs.telekinesis.ai](https://docs.telekinesis.ai/).

## Installation

For a complete walkthrough, refer to the [Installation guide.](https://docs.telekinesis.ai/getting-started/quickstart.html).

### Upgrading package

If package is installed previously, run below to upgrade to latest version:

```bash
python -m pip install --upgrade telekinesis-ai
```

## Quickstart

```bash
git clone https://github.com/telekinesis-ai/telekinesis-examples.git
cd telekinesis-examples
python examples/segmentation/run_cornea_examples.py
```

To run other examples, learn more about each Skill Group and how to use them:

- Object Detection 
```bash
python examples/detection/run_retina_examples.py                                # Object Detection
```

- Robotics
```bash
python examples/robotics/manipulators/set_joint_positions.py                     # Synapse motion
```

- Hardware
```bash
python examples/sensors/webcam/capture_image_example.py                         # Medulla (webcam)
```

- Communication
```bash
python examples/tutorials/babyros/writing_a_publisher_and_subscriber/publisher.py    # BabyROS
```

- Reinforcement Learning
```bash
cd examples/tutorials/reinforcement_learning/train_a_policy_in_gymnasium
python train_gymnasium.py config.yaml                                           # RLBotics
```



## Join The Telekinesis Community

Telekinesis Agentic Skill Library is just the beginning. We're building a community of contributors who grow the Physical AI Skill ecosystem—researchers, hobbyists, and engineers alike. If you have a Skill, we want to see it. Release it, let others use and improve it, and watch it deploy in real-world systems.

[Join our Discord community](https://discord.gg/S5v8bYAnc6) to connect, share, and build together.

## Documentation

- Full documentation: [docs.telekinesis.ai](https://docs.telekinesis.ai/)

## Citation

```bibtex
@software{telekinesis_ai,
  author = {Telekinesis GmbH},
  title  = {Telekinesis Agentic OS},
  year   = {2026},
  url    = {https://github.com/telekinesis-ai/telekinesis-examples},
  note   = {Apache-2.0}
}
```

## Support

- [GitHub Issues](https://github.com/telekinesis-ai/telekinesis-examples/issues) — Report bugs or request features
- [Discord](https://discord.gg/S5v8bYAnc6) — Community support and discussions
