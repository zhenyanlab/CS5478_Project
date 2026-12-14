"""Remove identified 50 g experiment samples (including archive members) in named project data roots."""
import argparse
import io
import json
import os
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

LIGHT_RUNS = set("more47 wide49 brake48 motion_train44 intercept45 intercept46 pilot46 selector49 strong50 catch46 impact31 impact32 impact33 impact34 impact35 impact36 moving41 moving42 stress43".split())
SOURCES = set("fresh52 independent54 policy55 fresh56 fresh58 fresh60 heavy51 heavy53".split())
RUNS = SOURCES | LIGHT_RUNS | set("solver100 expanded53 direct52 feedback52 plan60 diag56 whole57 whole58 stream_disk heavy59".split())
ARCHIVES = {"data58.zip":"whole58", "end53.zip":"expanded53", "more47raw.zip":"more47", "wide49raw.zip":"wide49"}
ZIP_NAMES=set("diag57 end53 fresh52 fresh58 fresh60 more47raw motion44 paired51 policy55 pre56 scale53 solver100 verified49 wide49raw data58".split())
DATA_SUFFIX=set(".npz .npy .mp4 .png .jpg .jpeg .csv .json .log .txt".split())
MISSING=object()


class Catalog:
    def __init__(self, results):
        self.root=results.resolve(strict=True)
        self.case={}
        self.names={}
        self.indices={}
        for source in SOURCES:
            for path in (results/source).glob("*/*/cases.json"):
                split,group=path.parent.parent.name,path.parent.name
                if split not in ("train","test"):continue
                for row in json.loads(path.read_text()):
                    if row.get("status")=="removed":continue
                    mass=row["spec"].get("ball_mass_kg",.05)
                    assert mass in (.05,.08), (path,mass)
                    self.case[source,split,int(group),row["id"]]=round(1000*mass)
        for folder in ("whole58/data","diag56"):
            import numpy as np
            for path in (results/folder).glob("*.npz"):
                if not path.stem.isdigit():continue
                with np.load(path,allow_pickle=False) as z:
                    name=str(z["name"])
                mass=self.name_mass(name)
                if mass is None:raise ValueError(name)
                self.indices[int(path.stem)]=mass
                self.names[name]=mass

    def mass(self,src,split,g,k):
        if src in LIGHT_RUNS:return 50
        return self.case.get((src,split,int(g),int(k)))

    def name_mass(self,name):
        parts=name.replace("\\","/").split("/")
        if parts[0] in LIGHT_RUNS:return 50
        if parts[0] in SOURCES and "examples" in parts:
            g,k=parts[parts.index("examples")+1].split("_")
            return self.mass(parts[0],"train",g,k)
        match=re.search(r"(?:^|/)(more47|wide49|heavy51|heavy53|fresh52|policy55)_(\d+)_(\d+)(?:_|\.|$)",name)
        if match:return self.mass(match[1],"train",match[2],match[3])
        return self.names.get(name)

    def drop(self,rel):
        p=PurePosixPath(rel)
        if len(p.parts)<2 or p.suffix.lower() not in DATA_SUFFIX:return False
        root,*rest=p.parts
        if root not in RUNS or "source" in rest or "delivery_source" in rest:return False
        if root in LIGHT_RUNS:
            # Carry-only initial states and source assets do not contain a projectile encounter.
            return p.name!="start.npz" and not p.name.startswith("control_")
        if root=="solver100":
            return p.name.startswith("impact") or p.name in ("manifest.json","teacher_early.json","teacher_train.json","audit.json","summary.json")
        if root=="stream_disk" and p.name in ("inference.json","rollout.npz"):return True
        if root in ("whole58","diag56") and p.suffix==".npz" and p.stem.isdigit() and (len(rest)==1 or rest[0]=="data"):
            return self.indices.get(int(p.stem))==50
        if root in SOURCES and len(rest)==3 and rest[0] in ("train","test") and p.stem.isdigit():
            return self.mass(root,rest[0],rest[1],p.stem)==50
        if root in ("policy55","fresh52") and rest[0] in ("solutions","test_diagnostics"):
            key=rest[2] if len(rest)>2 and rest[1]=="examples" else p.stem
            m=re.fullmatch(r"(\d+)_(\d+)",key)
            if m:return self.mass(root,"test" if rest[0]=="test_diagnostics" else "train",*m.groups())==50
        if root in ("expanded53","policy55") and rest[0] in ("samples","original","records"):
            return self.name_mass(p.name)==50
        if root=="whole57" and rest[0]=="frames":
            m=re.match(r"(\d+)_(\d+)",p.stem)
            if m:return self.mass("fresh56","test",*m.groups())==50
        if root=="whole58" and rest[0].startswith("fresh56_"):
            _,g,k=rest[0].split("_")
            return self.mass("fresh56","test",g,k)==50
        if root=="direct52" and rest[0].startswith("live_"):
            _,g,k=rest[0].split("_")
            return self.mass("fresh52","test",g,k)==50
        if root=="feedback52":
            if p.name in ("comparison.jpg","comparison.mp4"):return self.mass("fresh52","test",14,30)==50
            m=re.search(r"(\d+)_(\d+)",rest[0] if len(rest)>1 and rest[0]!="old_actions" else p.stem)
            if m:return self.mass("fresh52","test",*m.groups())==50
        if rest[0].startswith("actions_"):
            m=re.fullmatch(r"(independent|previous|fresh)_(\d+)_(\d+)",p.stem)
            if m:
                src={"expanded53":"independent54" if m[1]=="independent" else "fresh52","policy55":"policy55",
                     "diag56":"fresh56","whole57":"fresh56","whole58":"fresh56","fresh58":"fresh58","plan60":"fresh60"}.get(root)
                if src:return self.mass(src,"test",m[2],m[3])==50
        return False

    def clean(self,obj,rel):
        p=PurePosixPath(rel);root=p.parts[0]
        if p.name=="cases.json" and len(p.parts)==4 and root in SOURCES:
            return [dict(id=r["id"],status="removed") if "spec" in r and r["spec"].get("ball_mass_kg",.05)==.05 else self.clean_item(r,root) for r in obj]
        if root=="fresh52" and p.name in ("replay.summary.json","results.json","search.summary.json") and isinstance(obj,list):
            split="test" if "test_diagnostics" in p.parts else "train"
            return [r for r in obj if self.mass(root,split,*r[0].split("_"))!=50]
        if root in ("feedback52","direct52") and isinstance(obj,list) and obj and isinstance(obj[0],dict):
            obj=[r for r in obj if not ("group" in r and "id" in r and self.mass("fresh52","test",r["group"],r["id"])==50)]
        if root=="diag56" and p.name=="masks.json":
            obj=dict(obj,initial=[r for r in obj["initial"] if self.mass("fresh56","test",r["group"],r["id"])!=50])
        result=self.clean_item(obj,root)
        return None if result is MISSING else result

    def clean_item(self,obj,root):
        if isinstance(obj,list):
            return [v for r in obj if (v:=self.clean_item(r,root)) is not MISSING]
        if isinstance(obj,str):return MISSING if self.name_mass(obj)==50 else obj
        if not isinstance(obj,dict):return obj
        if obj.get("grams")==50 or obj.get("mass")==.05 or obj.get("ball_mass_kg")==.05:return MISSING
        if isinstance(obj.get("name"),str) and self.name_mass(obj["name"])==50:return MISSING
        if isinstance(obj.get("key"),str) and self.name_mass(obj["key"])==50:return MISSING
        mass_table="50" in obj and "80" in obj and set(obj).issubset({"all","0","50","80","old","new","bilateral_trials"})
        return {k:v for k,x in obj.items() if not (mass_table and k=="50") and (v:=self.clean_item(x,root)) is not MISSING}


def safe(path,base):
    if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()) or path.resolve()==base.resolve():
        raise ValueError(f"Path outside authorized data root: {path}")
    return path


def replacement(catalog,rel,raw):
    if PurePosixPath(rel).parts[0] not in RUNS or not rel.endswith(".json") or "/source/" in rel:return raw
    parsed=json.loads(raw.decode("utf-8-sig"))
    cleaned=catalog.clean(parsed,rel)
    if cleaned is None:return None
    if cleaned==parsed:return raw
    return json.dumps(cleaned,indent=2,ensure_ascii=False).encode("utf-8")


def archive(catalog,path,base,apply,stats):
    prefix=ARCHIVES.get(path.name,"")
    safe(path,base)
    edits={};members={}
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.is_dir():continue
            rel="/".join(filter(None,[prefix,info.filename.replace("\\","/")]))
            if catalog.drop(rel):edits[info.filename]=None
            elif rel.endswith(".json"):
                raw=z.read(info);new=replacement(catalog,rel,raw)
                if new!=raw:edits[info.filename]=new
            members[info.filename]=info.CRC
        if not edits:return
        stats["archive_entries_removed"]+=sum(v is None for v in edits.values())
        stats["archive_entries_filtered"]+=sum(v is not None for v in edits.values())
        if not apply:return
        keep={n for n in members if n not in edits or edits[n] is not None}
        if keep:
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,suffix=".partial") as f:tmp=Path(f.name)
            try:
                with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as dest:
                    for n in keep:
                        if n in edits:dest.writestr(n,edits[n])
                        else:
                            with z.open(n) as src,dest.open(n,"w",force_zip64=True) as out:shutil.copyfileobj(src,out)
                with zipfile.ZipFile(tmp) as dest:
                    assert set(dest.namelist())==keep and dest.testzip() is None
                    assert all(dest.getinfo(n).CRC==members[n] for n in keep if n not in edits)
            except BaseException:
                tmp.unlink(missing_ok=True);raise
    if keep:os.replace(tmp,path)
    else:path.unlink()


def run(results,apply,external=None,catalog=None):
    cat=catalog or Catalog(results);stats=Counter()
    roots=[(results.resolve(),"")]
    if external:
        roots.extend((p.resolve(),prefix) for p,prefix in [(external/"whole58","whole58"),(external/"runs/plan60","plan60"),(external/"runs/stream_check_01","stream_disk")] if p.is_dir())
    for base,prefix in roots:
        for folder in ([base] if prefix else [base/name for name in RUNS if (base/name).is_dir()]):
            for p in folder.rglob("*"):
                if not p.is_file():continue
                rel="/".join(filter(None,[prefix,p.relative_to(base).as_posix()]))
                if cat.drop(rel):
                    stats["files_removed"]+=1
                    if apply:safe(p,base).unlink()
                elif p.suffix==".json":
                    old=p.read_bytes();new=replacement(cat,rel,old)
                    if new==old:continue
                    if new is None:
                        stats["files_removed"]+=1
                        if apply:safe(p,base).unlink()
                    else:
                        stats["json_filtered"]+=1
                        if apply:
                            safe(p,base)
                            with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:f.write(new);tmp=f.name
                            os.replace(tmp,p)
    for base in [results.resolve()]+([external/"runs"] if external else []):
        for p in base.glob("*.zip"):
            if p.stem in ZIP_NAMES:archive(cat,p,base,apply,stats)
    return dict(stats)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("results",type=Path);ap.add_argument("--external",type=Path);ap.add_argument("--apply",action="store_true")
    args=ap.parse_args()
    catalog=Catalog(args.results)
    print(run(args.results,args.apply,args.external,catalog),flush=True)
    if args.apply:
        residual=run(args.results,False,args.external,catalog)
        print("Residual",residual,flush=True)
        assert not residual
