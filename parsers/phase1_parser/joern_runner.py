import subprocess
import os
import time
import shutil
import argparse

def run_joern_pipeline(verbose=False):
    """Run the Joern analysis pipeline on PetClinic"""

    # Setup paths
    script_dir = os.path.dirname(os.path.abspath(__file__))

    input_dir = os.path.join(script_dir, "input", "PetClinic")
    output_dir = os.path.join(script_dir, "output", "exports")
    cpg_output_dir = os.path.join(output_dir, "cpg")

    joern_cli_path = os.path.join(script_dir, "joern", "joern-cli")
    export_script = os.path.join(script_dir, "joern", "export.sc")  # <- Fixed line

    if os.path.exists(cpg_output_dir):
        if os.path.isdir(cpg_output_dir):
            shutil.rmtree(cpg_output_dir)
        else:
            os.remove(cpg_output_dir)
    os.makedirs(cpg_output_dir, exist_ok=True)

    # Joern executables
    joern_parse = os.path.join(joern_cli_path, "joern-parse.bat")
    joern_bat = os.path.join(joern_cli_path, "joern.bat")

    try:
        # --- Joern Parse Phase ---
        print("\n=== Joern Parse ===")
        print(f"📂 Input: {input_dir}")
        print(f"📁 Output CPG: {cpg_output_dir}")

        parse_cmd = [
            joern_parse,
            input_dir.replace(os.sep, '/'),
            "--output",
            cpg_output_dir.replace(os.sep, '/')
        ]
        subprocess.run(parse_cmd, check=True)
        time.sleep(2)

        # --- Joern Export Phase ---
        print("\n=== Joern Export ===")
        print(f"📜 Using export script: {export_script}")

        export_cmd = [
            joern_bat,
            f"--script={export_script.replace(os.sep, '/')}"
        ]
        subprocess.run(export_cmd, check=True)

        print(f"\n✅ Done. Output saved to: {output_dir}")
        return output_dir

    except subprocess.CalledProcessError as e:
        print(f"\n❌ Failed: {' '.join(e.cmd)}")
        raise
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output')
    args = parser.parse_args()
    output_dir = run_joern_pipeline(verbose=args.verbose)
    print(f"📦 methods.json and calls.json saved to: {output_dir}")
print(f"📦 methods.json and calls.json saved to: {output_dir}")
