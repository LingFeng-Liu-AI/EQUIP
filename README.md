# Revisiting Graph Collaborative Filtering: A Propagator-Conditioned Optimization Perspective

![AAAI 2027 Status](https://img.shields.io/badge/AAAI%202027-Accepted-success)

This repository contains the official implementation of the paper **"Revisiting Graph Collaborative Filtering: A Propagator-Conditioned Optimization Perspective"**, which has been accepted by **AAAI 2027**.

**Authors:**

Lingfeng Liu<sup>1</sup>, Hongyu Gu<sup>2</sup>, Ying Sun<sup>3,4</sup>, Shijin Wang<sup>5,6</sup>, Chao Wang<sup>1,5</sup>\*

*<sup>1</sup>School of Artificial Intelligence and Data Science, University of Science and Technology of China, Hefei, China*

*<sup>2</sup>School of the Gifted Young, University of Science and Technology of China, Hefei, China*

*<sup>3</sup>The 63rd Research Institute, National University of Defense Technology, Nanjing, China*

*<sup>4</sup>National Key Laboratory of Big Data and Decision, Changsha, China*

*<sup>5</sup>State Key Laboratory of Cognitive Intelligence, Hefei, China*

*<sup>6</sup>iFLYTEK AI Research, Hefei, China*

\*Corresponding author: Chao Wang ([wangchaoai@ustc.edu.cn](mailto:wangchaoai@ustc.edu.cn)).

---

The paper introduces **Propagator-Conditioned Optimization (PCO)**, an optimization-level perspective for studying how a fixed propagator affects the learning process in graph collaborative filtering. Based on the resulting design principles, the paper develops **EQUIP** (**EQUilibrated Inter-type Propagator**), a fixed propagator that uses prior-neutral inter-type support, sampler-aware exposure normalization, and regularized polar equalization.

## Propagator-Conditioned Optimization Perspective

The following figure summarizes the representation-shaping and optimization-conditioning views of the fixed-propagator form `E = PZ`.

![Propagator-Conditioned Optimization Perspective](assets/introduction.png)

## Technical Supplement

Additional theoretical analysis and proofs for PCO and EQUIP, omitted from the main paper due to space constraints, are available in the [technical supplement](assets/supplement.pdf). It covers initialization margins, early gradient pressure, optimization geometry, and EQUIP's theoretical guarantees.

## Repository Structure

The main files and directories are organized as follows:

```text
EQUIP/
├── assets/
│   ├── introduction.pdf
│   ├── introduction.png
│   └── supplement.pdf
├── dataset/
│   └── douban-book/
│       └── douban-book.inter
├── equip.py
├── README.md
└── train.py
```

- `equip.py`: EQUIP implementation and configuration.
- `train.py`: Training and evaluation entry point based on RecBole.
- `dataset/`: Dataset files in RecBole format.
- `assets/`: Illustrations used in this README and the paper's technical supplement.

## Environment Setup

A Conda environment can be created as follows:

```bash
conda create --name equip python=3.9
conda activate equip
```

Install the required packages:

```bash
pip install recbole==1.2.1
pip install torch==2.1.0
pip install numpy==1.26.0
pip install pandas==2.2.2
```

The implementation uses **[RecBole](https://github.com/RUCAIBox/RecBole)** as its training and evaluation framework.

## Dataset

This repository currently includes the **Douban-book** dataset. Its interaction file is located at:

```text
dataset/douban-book/douban-book.inter
```

By default, `train.py` trains and evaluates EQUIP on Douban-book using the configuration defined in `equip.py`.

## Running the Code

After activating the environment and installing the dependencies, run the following command from the repository root:

```bash
python train.py
```

## Citation

If you find our work helpful for your research, please cite our paper:

```bibtex
@misc{liu2026revisitinggraphcollaborativefiltering,
      title={Revisiting Graph Collaborative Filtering: A Propagator-Conditioned Optimization Perspective},
      author={Lingfeng Liu and Hongyu Gu and Ying Sun and Shijin Wang and Chao Wang},
      year={2026},
      eprint={2612.09108},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2612.09108},
}
```
