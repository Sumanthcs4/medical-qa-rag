import os

# Folders and files to ignore
IGNORED = {
    '__pycache__', '.git', '.idea', '.vscode', '.venv', 'venv', 'node_modules', '.DS_Store',
    '.env', '.pytest_cache', '.mypy_cache', '.ipynb_checkpoints', 'structure.txt'
}

def list_files(startpath, ignored=IGNORED):
    for root, dirs, files in os.walk(startpath):
        dirs[:] = [d for d in dirs if d not in ignored]
        files[:] = [f for f in files if f not in ignored]

        level = root.replace(startpath, '').count(os.sep)
        indent = '    ' * level
        print(f"{indent}{os.path.basename(root)}/")
        sub_indent = '    ' * (level + 1)
        for f in files:
            print(f"{sub_indent}{f}")

# Run and output to file
with open("structure.txt", "w", encoding="utf-8") as f:
    # Redirect print to the file
    import sys
    original_stdout = sys.stdout
    sys.stdout = f

    list_files(".")

    sys.stdout = original_stdout

print("📁 Clean structure saved to structure.txt")
