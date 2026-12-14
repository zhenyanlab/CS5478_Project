"""Mirror immutable simulation shards and verify SHA-256 before publishing catalogs."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from pack_position_data import read, write, digest


def execute(*args):
    return subprocess.run(args,check=True,stdout=subprocess.PIPE,timeout=240).stdout.decode("ascii").strip()


def remote_hash(host,path):
    return execute("ssh",host,"cd /d F:\\CS5478_Project && .venv\\Scripts\\python.exe -c "
                   f'''"import hashlib; print(hashlib.file_digest(open('{path}','rb'),'sha256').hexdigest())"''')


def mirror(dest,host,base):
    confirmed=set()
    consecutive_errors=0
    while True:
        try:
            execute("scp",f"{host}:{base}/remote.json",str(dest/"download.partial"))
            index=read(dest/"download.partial")
            for part in index["parts"]:
                path=dest/part["name"]
                if path in confirmed:
                    continue
                if not path.exists() or digest(path)!=part["sha256"]:
                    tmp=path.with_suffix(".download")
                    execute("scp",f"{host}:{base}/{path.name}",str(tmp))
                    if digest(tmp)!=part["sha256"]:
                        raise IOError(f"Invalid remote copy of {path.name}")
                    tmp.replace(path)
                confirmed.add(path)
                print("verified download",path.name,flush=True)
            (dest/"download.partial").replace(dest/"remote.json")
            local=read(dest/"local.json") if (dest/"local.json").exists() else dict(parts=[],done=False)
            for part in local["parts"]:
                path=dest/part["name"]
                if path in confirmed:
                    continue
                assert digest(path)==part["sha256"]
                remote=f"{base}/{path.name}"
                execute("scp",str(path),f"{host}:{remote}.upload")
                if remote_hash(host,remote+".upload")!=part["sha256"]:
                    raise IOError(f"Invalid upload of {path.name}")
                execute("ssh",host,"cd /d F:\\CS5478_Project && .venv\\Scripts\\python.exe -c "
                        f'''"from pathlib import Path; Path('{remote}.upload').replace('{remote}')"''')
                confirmed.add(path)
                print("verified upload",path.name,flush=True)
            if local["done"] and index["done"]:
                execute("scp",str(dest/"local.json"),f"{host}:{base}/local.json")
                if remote_hash(host,base+"/local.json")!=digest(dest/"local.json"):
                    raise IOError("local catalog mismatch")
                write(dest/"sync.json",dict(shards=len(confirmed),host=host,verified=True))
                return
            consecutive_errors=0
        except (subprocess.SubprocessError,OSError,json.JSONDecodeError) as e:
            consecutive_errors+=1
            print("sync interrupted",e,flush=True)
            if consecutive_errors>=3:
                raise
        time.sleep(15)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    mirror(args.dest,"cs5478","D:/CS5478_Data/runs/random_positions92/verified")
