"""Replay possible later grasps outside the expert-solvable denominator."""
from pathlib import Path
import sys
from retry_audit137 import mp,st,case,read,digest
from pack_position_data import write

OUT=Path('output/mt142')
ROOT=Path('results/heavy61_delivery')

def run(name):
    path=ROOT/name
    data=read(path/'results.json')
    score=read(path/'checked.json')
    assert digest(path/'results.json')==score['source']
    jobs=[(path/'eval'/data['run'],r) for r in data['rows']
          if not r['eligible'] and r['model']['caught'] and not r['model']['active']]
    with mp.Pool(6,st.init,(mp.Lock(),)) as pool:
        rows=pool.map(case,jobs)
    assert [v['index'] for v in rows]==[r['index'] for _,r in jobs]
    write(OUT/(name+'-unscored.json'),dict(source=score['source'],rows=rows))
    print(name,'unscored invalid',len(rows),'later stable',[v['index'] for v in rows if v['found'] and v['found']['stable']])

if __name__=='__main__':run(sys.argv[1])
