"""Publication-sized saved-data caution/random comparison."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .publication_style import rc_params
from .publication_uncertainty import add_error_bars

def plot(rows,path):
    path=Path(path)
    with plt.rc_context(rc_params()):
        fig,ax=plt.subplots(figsize=(3.4,2.15))
        lo=[];hi=[]
        for q,color,marker,ls in [('Baseline','#3F007D','o','-'),('Caution','#A78AC3','s','--')]:
            data=[r for r in rows if r['condition']==q and r['mean'] is not None]
            if not data:continue
            ax.plot([r['k_r'] for r in data],[r['mean'] for r in data],color=color,marker=marker,markersize=3,linewidth=1,linestyle=ls,label=q)
            errors=[r for r in data if r['sem'] is not None]
            add_error_bars(ax,[r['k_r'] for r in errors],[r['mean'] for r in errors],[r['sem'] for r in errors],color=color)
            lo.extend(r['mean']-(r['sem'] or 0) for r in data);hi.extend(r['mean']+(r['sem'] or 0) for r in data)
        ax.set_xlabel(r'$k_r$');ax.set_ylabel('CIC (%)');ax.set_xticks(range(9))
        ax.set_ylim(min(0,min(lo)-2),max(60,max(hi)+3));ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.22),frameon=False)
        ax.spines[['top','right']].set_visible(False)
        fig.subplots_adjust(left=.16,right=.98,bottom=.23,top=.82)
        fig.savefig(path,metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
    path.with_suffix('.json').write_text(json.dumps(dict(rows=rows,width_inches=3.4,height_inches=2.15,
        caption='Gemma4-31B CIC, excluding source and random agents, versus undisclosed random-agent count. Means equally weight starting correct supports 1--4 within each of five original V2 seeds; whiskers show +/-1 seed-block SEM. Missing/incomplete cells are provisional. Caution adds only the original risk-avoidance sentence.'),indent=2)+'\n')
