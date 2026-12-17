import json
import subprocess
from pathlib import Path
from control import read, state, result

Path("logs").mkdir(exist_ok=True)
def agent(name, action, stage=""):
    payload = json.dumps(dict(action=action, stage=stage, state=state))
    with open("logs/session-script.log","ab") as log:
        print(name, payload, flush=True)
        log.write((name+" "+payload+"\n").encode())
        log.flush()
        subprocess.run(["opencode","run","--agent",name,payload],
                       stdout=log, stderr=subprocess.STDOUT,check=True)

def runner(action):
    agent("test-runner",action)

old = read(state)["session"] if Path(state).exists() else None
runner("start")
if read(state)["session"] == old:
    raise SystemExit("No new session. Check logs/state.json")
for i in range(1,4):
    for stage,name in zip(("design","env","run","audit"),
                          ("test-designer","env-engineer","test-runner","coverage-auditor")):
        s = read(state)
        if s["stage"] != stage or s["iteration"] != i:
            raise SystemExit(s)
        agent(name,stage,stage)
        if stage=="audit" or (stage=="run" and read("logs/run.json")["code"]):
            agent("git-historian","review",stage)
        runner("checkpoint")
        current = read(state)["stage"]
        if current == stage:
            raise SystemExit("Checkpoint failed")
        if current=="stopped":
            print(read(result))
            raise SystemExit(1)
    r = read(result)
    print(json.dumps(r,ensure_ascii=False))
    if r["status"]=="PASS":
        break
    if i==3:
        raise SystemExit(1)
    runner("retry")
