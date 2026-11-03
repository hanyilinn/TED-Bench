"""Unified entry point; individual modules remain available for existing runs."""
import argparse
import importlib
import sys


COMMANDS = {
    'synthetic': ('quickstart', ['synthetic'], 'Create a synthetic integration fixture'),
    'prepare': ('quickstart', ['prepare'], 'Validate and prepare an explicit NPZ data contract'),
    'smoke': ('quickstart', ['run'], 'Run the small CPU reference evaluation'),
    'prepare-mi': ('prepare_mi_smoke', [], 'Export a real MI fixture from an existing cache'),
    'neural-smoke': ('neural_smoke', [], 'Run the real MI / EEGNetRef integration evaluation'),
    'report': ('report', [], 'Generate paired standard tables from registered historical results'),
    'verify': ('freeze', [], 'Verify the frozen evaluation rules'),
    'replay-mi': ('replay_mi', [], 'Replay one historical MI split with additional controls'),
    'queue-mi': ('queue_mi', [], 'Schedule the MI control replay across available GPUs'),
    'inventory-controls': ('inventory_controls', [], 'Freeze sleep/emotion replay assets and jobs'),
    'queue-controls': ('queue_controls', [], 'Schedule sleep/emotion controls across available GPUs'),
    'accept-controls': ('accept_controls', [], 'Validate complete sleep/emotion control coverage'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog='Use COMMAND --help for command-specific arguments.')
    parser.add_argument('command', choices=COMMANDS,
                        help='; '.join(f'{key}: {value[2]}' for key, value in COMMANDS.items()))
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        parser.print_help()
        return
    command = parser.parse_args(sys.argv[1:2]).command
    module, prefix, _ = COMMANDS[command]
    sys.argv = [f'python -m benchmark_v1 {command}', *prefix, *sys.argv[2:]]
    return importlib.import_module(f'benchmark_v1.{module}').main()


if __name__ == '__main__':
    raise SystemExit(main())
