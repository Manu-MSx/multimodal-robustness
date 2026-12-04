# Data access and third-party attribution

The quick-start reads scientific aggregates included here. Readers planning a model-level study should obtain the source data from their owners, check the applicable terms and verify the edition before preprocessing. Dataset names alone do not identify the populations, role assignments or evaluation realizations.

| Dataset | Acquisition and attribution | Studied representation |
|---|---|---|
| Fashion | Nirmal Sankalana, *Fashion Product Images and Text Dataset*. The provenance record reports MIT on the dataset card. Rights to individual product images, descriptions and downstream redistribution require separate review. [Dataset card](https://www.kaggle.com/datasets/nirmalsankalana/fashion-product-text-images-dataset) | Extracted inventory SHA-256 `35d11763f3b5464b33f71acc5caeb7b518852ff5f4cd3ac8cb971e34770a0b2b` |
| MM-IMDb | John Arevalo, Thamar Solorio, Manuel Montes-y-Gómez and Fabio A. González, *Gated Multimodal Units for Information Fusion*. Obtain the MM-IMDb distribution through the authors’ project and check the usage conditions for plots and posters. [Research paper](https://arxiv.org/abs/1702.01992) | Original archive SHA-256 `7facb412f84e8e707cf5c15bb58e4cf3ac12d33e6e944e1bdefebada1259a253` |
| N24News | Wang et al., *N24News: A New Dataset for Multimodal News Classification*, LREC 2022. The source repository and the news content have distinct provenance. [Authors’ distribution](https://github.com/billywzh717/N24News) · [Paper](https://aclanthology.org/2022.lrec-1.729/) | Authors’ ZIP SHA-256 `c9552da788ae81d901fb3dd91fdba6f75a750573584279c470a4b73b55e222cb` |

The original frozen image and text encoders were ResNet-50 (He et al.) and DistilBERT (Sanh et al.). The Fashion follow-up used TorchVision’s ResNeXt-50 32×4d ImageNet-1K V2 (ResNeXt by Xie et al.) and Google BERT-base uncased (Devlin et al.). The image weights had SHA-256 `1a0047aaa8b5f4685983624fae23f335fb44c300dd448d80ed9ed34ba584546d`; the BERT model and tokenizer revision was `86b5e0934494bd15c9632b12f734a8a67f723594`. Preprocessing and representation readout belong to the experimental definition. Model weights and tokenizer files should be obtained subject to their own terms. [TorchVision weights](https://download.pytorch.org/models/resnext50_32x4d-1a0047aa.pth) · [Pinned BERT source](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)

Raw observations, product identifiers, split memberships, donor assignments, checkpoints and per-product predictions are outside this distribution. The supplied support-stratum counts are aggregates over products sharing a range of gate-training support. Their denominators are part of the scientific result.

The study and its associated scientific summaries are attributed to Mritunjay Singh. The author has not granted an additional reuse license for this repository. Upstream dataset, software and pretrained-model notices remain applicable. The original software and later study used additional libraries; the aggregate replay distributed here requires only Python’s standard library.

## Access to additional experimental materials

Please contact me, Mritunjay Singh, at [mritunjay.239991@gmail.com](mailto:mritunjay.239991@gmail.com) to request available manifests, selected checkpoints or other materials for a specific study. Sharing is subject to applicable data restrictions and artifact availability. Known historical gaps are documented in the [reproduction guide](reproduction.md#resource-and-source-boundaries).
