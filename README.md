# Odd-One-Out Image Groups: a 16.6K-Parameter CNN + Relation Network

Given a group of five 32×32 grayscale images, find the one that doesn't belong. Four images share a hidden
property; the model never sees what that property is and has to learn it from the groups. The catch: the model
may use **at most 25,000 trainable parameters**.

**16,609 parameters · 87.33% validation accuracy · 73.80% on the class Kaggle public leaderboard
(random chance: 20%, logistic-regression baseline: 19.4%)**

![Sample groups, outlier in red](figures/sample_groups.png)

## Approach

The model compares each image with the rest of its group instead of classifying images one by one.

```mermaid
flowchart LR
    A["5 images<br/>32×32"] --> B["Shared CNN encoder<br/>3×3 conv + 3 depthwise-separable blocks<br/>16→32→64→64 channels"]
    B --> C["Spatial dropout 0.4<br/>+ global average pooling<br/>→ 64-d feature per image"]
    C --> D["L2-normalize, then<br/>mean of the other 4 images"]
    D --> E["Concatenate [image, others]<br/>128-d → MLP → outlier score"]
    E --> F["Softmax over 5 positions"]
```

| Choice | Why |
|---|---|
| Depthwise separable convolutions | About 8–9× fewer parameters per 3×3 layer than standard convolutions, so the encoder can be 4 layers deep within budget |
| Global average pooling instead of flattening | Flattening the last feature map would feed 1,024 values to the MLP; pooling keeps it at 64 |
| "Mean of the others" relation step | The outlier is defined by the group, so each image is scored against the other four |
| Permutation augmentation | Shuffling the 5 positions (and moving the label with them) stops the model from learning position shortcuts |
| Random crop with reflection padding, flips | More variety from only 3,000 training groups |
| Label smoothing 0.1, AdamW (weight decay 0.05), cosine schedule over 500 epochs | Regularization for a small dataset |
| Test-time augmentation (flips, 90° rotation) | Averaging predictions over views added 2–3 points on the leaderboard |

## What we learned

- **Relational reasoning beats a plain CNN of the same size** at this task.
- **More capacity hurt:** scaling the same architecture up to ~23K parameters made validation accuracy worse,
  because with 3,000 groups extra capacity mostly memorizes noise.
- **Regularization closed the gap:** raising weight decay (0.01 → 0.05) and spatial dropout (0.1 → 0.4), and
  lowering label smoothing (0.3 → 0.1), shifted the model from memorizing to generalizing.
- **The leaderboard score (73.8%) is well below validation (87.3%)**, a sign the model still overfits the
  training distribution; a larger or more varied validation set would catch this earlier.

## How to run

The dataset was provided by the course and is not included. With the `.npy` files in a `datasets/` folder:

```bash
pip install -r requirements.txt
jupyter notebook odd_one_out_cnn.ipynb
```

A GPU is recommended for the 500-epoch training run.

## Team and my role

Mini-project 3 for COMP 551 (Applied Machine Learning), McGill University, Winter 2026.
Team: Zijia Zhang, Ernest Li, Xiaoyi Xu. All three of us designed, trained and compared the models together.

**My part:** model development and experiments with the team, and co-writing the Methods, Results & Analysis
and Discussion sections of the report.

Author: Zijia Zhang · [LinkedIn](https://www.linkedin.com/in/zijia-zhang04/) · [Portfolio](https://zhangaiyou07.github.io)
