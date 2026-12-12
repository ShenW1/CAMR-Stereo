import json
import os

def save_args_to_json(args, logdir):
    """将参数保存为JSON格式"""
    args_file = os.path.join(logdir, 'args.json')
    with open(args_file, 'w') as f:
        json.dump(vars(args), f, indent=4, sort_keys=True)
    print(f"Arguments saved to {args_file}")
