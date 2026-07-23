import shutil
from pathlib import Path
import os

def clear_output_folders(confirmed: bool = False) -> None:
    output_folders = [
        "modules/queue_policy/output/",
        "modules/queue_policy/logs/",
        "modules/overtime/output/",
        "modules/overtime/logs/",
        "modules/preprocessing_blocks/output/",
        "modules/preprocessing_blocks/logs/",
        "modules/ot_scheduling/output/",
        "modules/ot_scheduling/logs/",
        "modules/long_term/output/",
        "modules/long_term/logs/",
        "logs/",
        "output/"
    ]
    
    if not confirmed:
        confirmation = input("Are you sure you want to delete all output files from all modules? (yes/no): ").strip().lower()
        if confirmation not in ['yes', 'y']:
            print("Operation cancelled.")
            return
    
    for folder in output_folders:
        folder_path = Path(folder)
        if folder_path.exists():
            try:
                shutil.rmtree(folder_path)
                print(f"✓ Deleted: {folder}")
            except Exception as e:
                print(f"✗ Error deleting {folder}: {e}")
        else:
            print(f"⊘ Not found: {folder}")

if __name__ == "__main__":
    # if the user execute the file with the argument "yes", no need to ask for confirmation
    args = os.sys.argv[1:]
    confirmation = False
    if "yes" in args or "y" in args:
        confirmation = True

    clear_output_folders(confirmation)