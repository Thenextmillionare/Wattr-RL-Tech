# Pre-Final Negative Result and Protocol Change

Before freezing the competition configuration, we ran one process-diagnostic seed at a smaller
512,000-step budget. We inspected its learning curves and a preliminary comparison with the
transparent energy-shaping controller. A single diagnostic seed is not reliable comparative
evidence, and the pilot artifacts are not part of the certified release, so this repository makes
no quantitative pilot claim. The observation prompted a symmetric under-training check rather
than a change that favoured one learned method.

The only resulting protocol change was to extend **both** learned methods to the same 1,024,000-step
budget. Network widths, reward, scenarios, optimizer settings, rollout length, evaluation episode
count, and classical controller were not changed to favour the custom implementation. The final
three seeds are trained from scratch under the checked-in configuration.

During that diagnostic we inspected episode seeds `10000–10049`. Those starts are therefore not
held out anymore. Before final training or result generation, we moved the certified final
evaluation partition to the previously unseen range `20000–20049`. The learning-curve partition
remains `5000+`. The evaluator verifies that all declared seed partitions are disjoint.

The 512,000-step checkpoints are not submission checkpoints and are intentionally excluded from
the certified artifact grid. This note records why the budget changed and prevents the pilot from
being mistaken for a final or selectively omitted experiment.
