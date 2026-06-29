from trainer import Trainer
from param_parser import parameter_parser
import os
import sys
import torch
import random
from datetime import datetime
from utils import create_dir_if_not_exists, log_args, write_log_file, load_args_from_log


def main():
    """
    Parsing command line parameters, reading data, fitting and scoring a GraSP model.
    """
    args = parameter_parser()

   
    if args.load:
        log_dir = os.path.dirname(args.load)
        log_path = os.path.join(log_dir, 'log.txt')
        args = load_args_from_log(log_path, args)
        args.load = sys.argv[sys.argv.index('--load') + 1]
        current_run_dir = os.path.dirname(args.load)
        args.log_file_path = os.path.join(current_run_dir, 'log.txt')
        args.model_save_path = args.load
        write_log_file(args.log_file_path, f"\n{'='*60}")
        write_log_file(args.log_file_path, f"加载模型进行测试: {args.load}")
        write_log_file(args.log_file_path, f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        write_log_file(args.log_file_path, f"{'='*60}\n")
    else:
        if not hasattr(args, 'log_path') or args.log_path is None:
            args.log_path = "MPFERLogs"  

        signature = args.dataset + '_' + datetime.now().strftime("%Y-%m-%d_%H-%M-%S") \
                    + '-' + str(random.randint(100000, 1000000))
        current_run_dir = os.path.join(args.log_path, signature)
        create_dir_if_not_exists(current_run_dir)
        args.log_file_path = os.path.join(current_run_dir, 'log.txt')
        log_args(args.log_file_path, args)
        args.model_save_path = os.path.join(current_run_dir, 'best_model.pt')
        write_log_file(args.log_file_path, f"Set model save path to: {args.model_save_path}")

    trainer = Trainer(args)

    if args.load:
        trainer.load()
    else:
        trainer.fit()
    trainer.score()
    if args.save:
        trainer.save()

    if args.notify:
        # import os
        # import sys

        if sys.platform == "linux":
            os.system('notify-send SimGNN "Program is finished."')
        elif sys.platform == "posix":
            os.system(
                """
                    osascript -e 'display notification "GraSP" with title "Program is finished."'
                """
            )
        else:
            raise NotImplementedError("No notification support for this OS.")


if __name__ == "__main__":
    main()
