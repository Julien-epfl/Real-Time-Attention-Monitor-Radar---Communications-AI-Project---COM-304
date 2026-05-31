import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import argparse
from utils.radar import radar

current_dir = os.getcwd()

# Map each scenario name to its attention label folder
LABEL = {
    "sitting_still": "attentive",
    "writing":       "attentive",
    "phone":         "distracted",
    "head_nodding":  "distracted",
    "fidgeting":     "distracted",
    "standing_up":   "active",
    "hand_raising":  "active",
}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",   type=str, default='', help="Lua config script to run (without .lua), e.g. scripts/1843_config_lowres")
    parser.add_argument("--exp_name", type=str, default='test', help="Capture name, e.g. sitting_still_rep01")
    parser.add_argument("--label",    type=str, default='', help="Override label folder (attentive/distracted/active). Auto-detected from exp_name if omitted.")
    return parser.parse_args()


def main(args):
    # determine label folder
    label = args.label
    if not label:
        for scenario, lbl in LABEL.items():
            if args.exp_name.startswith(scenario):
                label = lbl
                break
    if not label:
        label = "unlabelled"

    exp_path = os.path.join(current_dir, 'data', label)
    if not os.path.isdir(exp_path):
        os.makedirs(exp_path)

    record_lua_script = os.path.join(current_dir, 'scripts', '1843_record.lua')
    config_lua_script = os.path.join(current_dir, f'{args.config}.lua')

    radar1 = radar()

    if args.config:
        radar1.mmwave_config(config_lua_script)

    out_file = os.path.join(exp_path, f"{args.exp_name}_Raw_0.bin")
    if os.path.isfile(out_file):
        print(f"Warning: {out_file} already exists and will be overwritten!")

    radar1.mmwave_capture(args.exp_name, exp_path, record_lua_script)
    print(f"Saved → data/{label}/{args.exp_name}_Raw_0.bin")


if __name__ == "__main__":
    args = parse_args()
    main(args)
