# Behavior cloning training

The [TTT recipe](../../configs/experiment/train_ttt.yaml) trains a policy to
predict expert actions across sequences of demonstrations. Within each sequence,
trajectory gradient descent updates the fast weights between episodes. See the
[root README](../../README.md#training) for launch commands.

## BC data

Training uses PIRLNav-HD and Habitat-Web. Follow the
[setup guide](../../setup/README.md#datasets) to prepare both datasets. The
[validation manifest](../../assets/bc_data_split/val.json) specifies the held-out
episodes and their sequence order.

| Setting | Controls |
| --- | --- |
| `bc_data_max_segment_turns` | Maximum turns per demonstration segment. The recipe splits longer training demonstrations into segments of up to 500 turns. |
| `bc_data_episodes_per_sequence` | Maximum number of same-scene segments in one training sequence. The recipe uses four. |
| `min_pixels` and `max_pixels` | Pixel area bounds for each resized camera frame. Larger frames use more visual tokens. |
| `bc_sort_buffer_size` | Number of sequences sorted by estimated length at a time. The recipe uses 8,192. Set it to `0` to skip length sorting. |

Length sorting groups sequences with similar compute costs into global batches
to reduce GPU idle time. The sampler then shuffles the full list of batches,
keeping each batch intact to avoid a short-to-long training curriculum.

## TTT configurations

| Setting | Controls |
| --- | --- |
| `ttt_fast_weight_mode` | `base_mlp` adapts the original decoder MLP. `parallel_mlp` adapts an added MLP branch, as used in the recipe. |
| `ttt_suffix_layers` | Number of final decoder layers whose MLP weights adapt. |
| `ttt_inner_lr` | Target learning rate for fast-weight updates between episodes during BC. |
| `ttt_mini_batch_size` | Number of demonstration turns per fast-weight update. |

See the [training defaults](../../configs/train.yaml) for the full configuration.
Pass overrides as `training.<setting>=<value>` to the training script.
