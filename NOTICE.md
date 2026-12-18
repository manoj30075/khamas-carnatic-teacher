# Attribution and scope

The MIT license in this directory covers the Khamas source code and documentation in the teacher source distribution. It grants no rights to model parameters, recordings, likenesses, performances or other third-party material. This package includes no audio and no learned weights.

## Model lineage

Khamas adapted the four-source Hybrid Transformer Demucs model to Carnatic performances. The first fine-tune started from the upstream four-source checkpoint with signature `955717e8`. The second started from that first fine-tune. Training changed the learned parameters and assigned the four outputs to Carnatic sources.

- Simon Rouard, Francisco Massa and Alexandre Défossez. [Hybrid Transformers for Music Source Separation](https://arxiv.org/abs/2211.08553), ICASSP 2023.
- [Demucs](https://github.com/adefossez/demucs) v4.1.0. See [the upstream MIT code notice](DEMUCS-LICENSE.txt). The [maintainer’s license section](https://github.com/adefossez/demucs#license) describes uncertainty around pretrained weights. This project does not grant a license to those weights or the fine-tuned checkpoint.

## Training and evaluation data

Venkatakrishnan Vaidyanathapuram Krishnan, Noel Alben, Anish Nair and Nathaniel Condit-Schultz. [Sanidha, a studio-quality multi-modal dataset for Carnatic music](https://arxiv.org/abs/2501.06959), ISMIR 2024. The [Georgia Tech dataset page](https://ccml.gtcmt.gatech.edu/data/Sanidha/) provides the performer credits, access instructions and [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/).

The training procedure grouped individual microphones, built mixtures, adjusted levels, remixed sources and simulated rooms and microphones. Concert 03 supplied the held-out concert. Obtain recordings separately and observe the terms applicable to the copy used. Credit does not imply endorsement by the performers, the authors or their institutions.
