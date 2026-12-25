# Brain Age Estimation from 7T MRI

## Project Overview

This project investigates brain-age estimation from MRI scans, with 
particular focus on model generalisation to 7T MRI data, image 
preprocessing and age-dependent prediction bias.

Two different approaches to brain-age estimation are investigated.

## Repository Structure

### Approach 1 – Pre-trained Deep Learning Models

This approach investigates the generalisability of pre-trained 
brain-age models developed by the MIDI Consortium to previously 
unseen 7T MRI data.

The original BrainAge inference pipeline was adapted to support:

- Multiple pre-trained models.
- Different image preprocessing configurations.
- Evaluation of model performance.
- Investigation of age-dependent prediction bias.

### Approach 2 – Normative Inversion

This approach investigates an alternative method for brain-age 
estimation based on regional brain volumes.

Age-dependent normative distributions are fitted to a healthy 
reference population and subsequently inverted to estimate brain age 
through maximum likelihood estimation.

The pipeline includes:

- Fitting of age-dependent normative models.
- Volumetric outlier identification and exclusion.
- Cross-validated brain-age estimation.
- Comparison with ridge regression.
- Evaluation of prediction performance and age-dependent bias.

## Getting Started

Each approach is organised in a dedicated directory containing 
the corresponding scripts, environment specifications and README 
with detailed instructions for setup and execution.
