import debugpy
import subprocess
import sys
import os

# Listen on localhost because VS Code is now "inside" the same environment
debugpy.listen(("127.0.0.1", 5678))
print("DEBUGGER: Waiting for VS Code to attach...")
debugpy.wait_for_client()
print("DEBUGGER: Attached! Starting Flower...")

# The command you want to run
command = ["flwr", "run", ".", "--stream"]
#command = ["python", "/home/hlemon/work/paper_impl/mnist/quickstart-pytorch/mnistcnnnoniid/task.py"]
try:
    subprocess.run(command, check=True)
    #os.execvpe(command[0], command, os.environ)
except Exception as ex:
    print(f"Error launching command: {ex}")
    sys.exit(1)
