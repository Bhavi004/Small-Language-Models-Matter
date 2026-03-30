from .add import cmd_add
from .drop import cmd_drop
from .ls import cmd_ls
from .tree import cmd_tree
from .map import cmd_map
from .run import cmd_run
from .clear import cmd_clear
from .exit import cmd_exit
from .help import cmd_help

COMMANDS = {
    "help": cmd_help,
    "add": cmd_add,
    "drop": cmd_drop,
    "ls": cmd_ls,
    "tree": cmd_tree,
    "map": cmd_map,
    "run": cmd_run,
    "clear": cmd_clear,
    "exit": cmd_exit,
    "quit": cmd_exit,
}
