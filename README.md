# AgroGenius

AgroGenius is a partial open-source release of the core model code behind the Sinong Intelligent Breeding Platform, an agricultural technology initiative developed by the Key Laboratory of Bioinformatics at Harbin Institute of Technology, Ministry of Education.

The platform is designed to address major bottlenecks in modern crop breeding through the deep integration of biotechnology and artificial intelligence. Traditional breeding remains constrained by limited genomic understanding, with human knowledge of plant genomes still estimated at only about 10% to 15%, and by the difficulty of predicting complex traits controlled by many genes with small effects.

As one of the few teams globally with combined strengths in biotechnology and AI, the HIT Sinong team was among the first to overcome key technical barriers in crop telomere-to-telomere genome sequencing and to systematically advance the prediction of polygenic traits driven by many subtle genetic effects.

This repository publishes a selected subset of the model code under the project name AgroGenius, including:

- A plant genome language model training implementation
- A hierarchical downstream phenotype classification pipeline
- An evaluation script for downstream prediction tasks

## Repository Scope

This repository intentionally contains only part of the overall project:

- Core model training code in `plant_lm_train.py`
- Downstream fine-tuning code in `finetune_hier_classifier.py`
- Downstream evaluation code in `downstream.py`

It does not include:

- Private datasets
- Trained checkpoints
- Internal deployment components
- Platform-side services and product code

## Technical Highlights

- 6-mer tokenization for plant genomic sequences
- Transformer-based sequence modeling for large-scale plant genomes
- Species-aware representation learning
- Hierarchical phenotype classification for downstream breeding tasks
- Support for long-context genomic modeling and phenotype prediction

## Environment

Recommended Python version: 3.10+

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Files

- `plant_lm_train.py`: core pretraining model and training pipeline
- `finetune_hier_classifier.py`: downstream phenotype fine-tuning
- `downstream.py`: evaluation and batch inference utilities

## Disclaimer

This repository is a research-oriented partial release intended for academic communication and technical demonstration. Production platform capabilities, full breeding workflows, data assets, and commercial deployment components are not included in this public package.
