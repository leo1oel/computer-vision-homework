#import "template.typ": *

// Take a look at the file `template.typ` in the file panel
// to customize this template and discover how it works.
#show: project.with(
  title: "Computer Vision: Homework 4",
  authors: (
    (name: "Yiming Liu", phone: "2023010747"),
  ),
)
= Introduction
== Hyperparameters

| Parameter | Value |
|-----------|-------|
| dataset | cityscapes |
| model | deeplabv3plus_mobilenet |
| learning_rate | 0.1 |
| batch_size | 64 |
| crop_size | 768 |
| output_stride | 16 |
| cv_folds | 3 |
| total_iterations | 15000 |
| loss_type | cross_entropy |
| weight_decay | 0.0001 |
| lr_policy | poly |
| ablation_study | None |
| ablation_params | None |

== Cross-Validation Results

**Mean mIoU:** 0.6642 ± 0.0031

**Mean Accuracy:** 0.9461 ± 0.0004

=== Per-Fold Results

| Fold | mIoU | Accuracy | Training Time (min) |
|------|------|----------|--------------------|
| 0 | 0.6625 | 0.9460 | 777.2 |
| 1 | 0.6685 | 0.9467 | 768.2 |
| 2 | 0.6616 | 0.9456 | 737.8 |

== Visualizations

=== Training Curves
#image("learning_rate.png")
#image("training_loss.png")

=== Cross-Validation Results


#image("cross_validation_results.png")
= Architecture/Algorithm
= Results
= Discussion(Analysis)
= Conclusion
= References