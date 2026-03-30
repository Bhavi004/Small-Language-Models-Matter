from rich.tree import Tree

def cmd_tree(shell, args):
    """Show stylized directory tree."""
    tree = Tree(f":open_file_folder: [bold blue]{shell.target_dir.name}[/bold blue]")
    _build_tree(shell, shell.target_dir, tree)
    shell.console.print(tree)

def _build_tree(shell, path, tree_node):
    try:
        for item in sorted(path.iterdir()):
            if item.name.startswith(".") or item.name == "__pycache__":
                continue
            
            if item.is_dir():
                branch = tree_node.add(f":file_folder: [bold yellow]{item.name}/[/bold yellow]")
                _build_tree(shell, item, branch)
            else:
                is_in_context = item.resolve() in shell.in_chat_files
                style = "bold green" if is_in_context else "none"
                prefix = "[bold green]✓[/bold green] " if is_in_context else ""
                tree_node.add(f"{prefix}[{style}]{item.name}[/{style}]")
    except PermissionError:
        pass
