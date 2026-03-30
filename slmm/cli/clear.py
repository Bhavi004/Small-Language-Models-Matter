import os

def cmd_clear(shell, args):
    """Clear the terminal screen."""
    os.system('cls' if os.name == 'nt' else 'clear')
