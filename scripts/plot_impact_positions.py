"""Plot one measured gripper position per successful training scene."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

from pack_position_data import read


def draw(rows,dest):
    points=np.asarray([r["impact_xyz"] for r in rows])*100.
    crossing=np.array([r.get("crossing",False) for r in rows])
    layers=np.searchsorted([46.,54.],points[:,2])
    regular=FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    bold=FontProperties(fname="C:/Windows/Fonts/msyhbd.ttc")
    fig,axes=plt.subplots(1,3,figsize=(13.4,6.3),facecolor="#f8fafc")
    fig.subplots_adjust(left=.066,right=.978,top=.74,bottom=.18,wspace=.22)
    ink="#122d43"
    fig.text(.05,.90,"红球撞击瞬间的夹爪位置",fontproperties=bold,fontsize=22,color=ink)
    fig.text(.05,.826,f"每个点代表一个独立场景，共 {len(rows):,} 条空中重抓成功示范。按夹爪中心高度分层，俯视机械臂工作区。",fontproperties=regular,fontsize=12,color="#456178")
    colors=["#0e7590","#dd642e"]
    for layer,(ax,label) in enumerate(zip(axes,["低位   Z ≤ 46 cm","中位   46 < Z ≤ 54 cm","高位   Z > 54 cm"])):
        mask=layers==layer
        for i in (0,1):
            xy=points[mask&(crossing==i)]
            ax.scatter(xy[:,0],xy[:,1],s=5.5,color=colors[i],alpha=.56,edgecolors="none")
        for x in [40,52]:
            ax.axvline(x,color="#69859a",lw=.85,ls="--",alpha=.72)
        for y in [-9,9]:
            ax.axhline(y,color="#69859a",lw=.85,ls="--",alpha=.72)
        ax.set_xlim(20,72)
        ax.set_ylim(-36,36)
        ax.set_xticks([20,30,40,50,60,70])
        ax.set_yticks([-30,-20,-10,0,10,20,30])
        ax.tick_params(colors="#48667b",labelsize=9,length=0,pad=6)
        ax.set_xlabel("X (cm)",color=ink)
        if layer==0:
            ax.set_ylabel("Y (cm)",color=ink)
        ax.set_title(label,fontproperties=bold,loc="left",fontsize=12,pad=13,color=ink)
        ax.set_title(f"{mask.sum():,} 条",fontproperties=regular,loc="right",fontsize=11,pad=13,color="#456178")
        for spine in ax.spines.values():
            spine.set_edgecolor("#ccdbe3")
    fig.legend([Line2D([],[],marker="o",ls="",color=c,markersize=7) for c in colors],
               ["随机搬运轨迹","穿过中心区域的补充轨迹"],prop=regular,loc="lower left",
               bbox_to_anchor=(.048,.023),frameon=False,ncol=2,handletextpad=.4)
    fig.text(.955,.048,"80 克红球    /    单位为厘米    /    MuJoCo 仿真",fontproperties=regular,ha="right",fontsize=10,color="#456178")
    assert (points[:,0]>=20).all() and (points[:,0]<=72).all() and (abs(points[:,1])<=36).all()
    fig.savefig(dest,dpi=125)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    out=p.parse_args().dest
    draw(read(out/"strict_training.json"),out/"impact_positions.png")
