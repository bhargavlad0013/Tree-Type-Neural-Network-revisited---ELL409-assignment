# Tree-Type Neural Networks Revisited (ELL409)

Bhargav Lad, 2024MT60942

## Assignment
Build the tree-type network (TTNN) from the tutorial with a small neural network at every node, on **CIFAR-10 (cat vs dog)** and **Cats-vs-Dogs**, and fit the training set exactly. Then:
1. choose features for the tree and reach 100% training accuracy;
2. look for double descent after the interpolation point;
3. visualise the receptive fields of the nodes;
4. make the network as small as possible.

## Approach
- Nodes are linear units or one-hidden-layer MLPs of width `h`. Each node's mistakes are fixed by an A-child (raises the score) and a B-child (lowers it), with closed-form edge weights, so the full tree has zero training error.
- Features: frozen ImageNet ResNet-18 (layer3), PCA to 64 dimensions.
- Size is the total parameter count; the ten-class case uses one tree per class.
- Double descent is studied by sweeping the width of the root node with label noise; receptive fields are measured by occlusion.

## Results
- The tree with linear nodes needs 248 to 378 nodes; the smallest exact network is a single 32-unit node with 2,113 to 2,818 parameters.
- The root node shows double descent in 16 of 16 settings, with the peak at the interpolation threshold.
- Full results, figures and discussion: `report/TTNN_submission.pdf`.

## Repository
- `src/ttnn` library, `scripts/` experiments, `configs/`, `tests/`
- `report/` LaTeX source, `make_assets.py` (rebuilds every figure and table from `report/data`), and the PDF
- `docs/decisions.md` design decisions

Datasets, cached features and raw experiment outputs are not included (size); `scripts/01_prepare.py` downloads the data and the experiment scripts regenerate the rest. Install with `pip install -e .`.
