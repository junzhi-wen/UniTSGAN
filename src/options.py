import argparse


class Options:
    def __init__(self):
        parser = argparse.ArgumentParser(
            description="Clean PreTSGAN experiment runner"
        )

        parser.add_argument("--data_dir", required=True, help="Dataset directory")
        parser.add_argument("--train_pattern", type=str, default="TRAIN")
        parser.add_argument("--test_pattern", nargs="+", default=None)
        parser.add_argument("--minority_class", nargs="+", required=True)
        parser.add_argument("--output_dir", default="./logs")
        parser.add_argument("--log_name", default="PreTSGAN")
        parser.add_argument("--result_file", default="PreTSGAN_results")

        parser.add_argument("--epochs", type=int, default=2000)
        parser.add_argument("--batch_size", type=int, default=32)
        parser.add_argument("--save_every", type=int, default=2)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--gpu", type=str, default=None)

        parser.add_argument("--clf_weight_D", type=float, default=0.5)
        parser.add_argument("--clf_weight_G", type=float, default=0.5)
        parser.add_argument("--l1_lambda_D", type=float, default=1e-4)
        parser.add_argument("--l1_lambda_G", type=float, default=0.0)
        parser.add_argument("--train_steps_D", type=int, default=1)
        parser.add_argument(
            "--balance_mode",
            choices=["undersample", "oversample", "batch"],
            default="undersample",
        )

        parser.add_argument(
            "--evaluation_mode",
            choices=["none", "classification", "generation", "both"],
            default="none",
            help="Choose discriminator evaluation, generator evaluation, or both.",
        )
        parser.add_argument("--eval_batch_size", type=int, default=64)
        parser.add_argument("--eval_interval", type=int, default=2)
        parser.add_argument("--eval_hidden_size", type=int, default=128)
        parser.add_argument("--eval_num_layers", type=int, default=2)
        parser.add_argument("--eval_lr", type=float, default=1e-3)
        parser.add_argument("--eval_epochs", type=int, default=200)
        parser.add_argument("--eval_lambda_l1", type=float, default=1e-4)
        parser.add_argument("--eval_lambda_l2", type=float, default=1e-4)

        parser.add_argument("--load_G", action="store_true")
        parser.add_argument("--load_D", action="store_true")
        parser.add_argument("--G_path", default=None)
        parser.add_argument("--D_path", default=None)
        parser.add_argument("--change_output_G", action="store_true")
        parser.add_argument("--change_output_D", action="store_true")

        parser.add_argument("--pretrain_generator", action="store_true")
        parser.add_argument("--pretrain_epochs", type=int, default=50)
        parser.add_argument("--pretrain_mask_ratio", type=float, default=0.15)
        parser.add_argument("--pretrain_noise_std", type=float, default=0.10)

        parser.add_argument("--d_model_G", type=int, default=64)
        parser.add_argument("--n_heads_G", type=int, default=8)
        parser.add_argument("--num_layers_G", type=int, default=1)
        parser.add_argument("--dim_feedforward_G", type=int, default=256)
        parser.add_argument("--pos_encoding_G", type=str, default="learnable")

        parser.add_argument("--d_model_D", type=int, default=64)
        parser.add_argument("--n_heads_D", type=int, default=8)
        parser.add_argument("--num_layers_D", type=int, default=1)
        parser.add_argument("--hidden_dim", type=int, default=128)
        parser.add_argument("--dim_feedforward_D", type=int, default=256)
        parser.add_argument("--pos_encoding_D", type=str, default="learnable")

        parser.add_argument("--lr_G", type=float, default=1e-4)
        parser.add_argument("--lr_D", type=float, default=5e-5)

        self.parser = parser

    def parse(self):
        args = self.parser.parse_args()
        args.minority_class = [int(c) if str(c).isdigit() else c for c in args.minority_class]
        args.evaluate_D = args.evaluation_mode in {"classification", "both"}
        args.evaluate_G = args.evaluation_mode in {"generation", "both"}
        if args.test_pattern is None:
            args.test_pattern = ["TEST"]
        return args
