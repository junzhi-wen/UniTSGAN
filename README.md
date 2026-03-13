# UniTSGAN: A Unified GAN-based Framework for Imbalanced Time Series Generation and Classification



Run from the repository root:

```bash
python ./src/main.py --help
```

Use:

- `--evaluation_mode classification`
- `--evaluation_mode generation`
- `--evaluation_mode both`
- `--evaluation_mode none`

Use `--pretrain_generator` to add an optional generator pretraining stage before adversarial training. The pretraining uses denoising reconstruction on minority-class sequences with the same generator architecture and the same `lr_G` / batch size settings you pass for the main experiment. The corruption is a mix of random masking and Gaussian noise, and the target is the clean minority sample.

`SWAN-SF` is supported through multi-pattern evaluation. Pass all validation/test splits to `--test_pattern`, for example:

```bash
python clean_pretsgan/src/main.py \
  --data_dir ../mvts_transformer/MVTS_datasets/SWAN-SF \
  --train_pattern ENTIRE_P1 \
  --test_pattern ENTIRE_P2 TEST_P3_4PARAMETER TEST_P4_4PARAMETER TEST_P5_4PARAMETER \
  --minority_class 1 \
  --evaluation_mode both
```
