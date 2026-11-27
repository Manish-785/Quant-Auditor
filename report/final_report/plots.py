import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'mathtext.fontset':'cm','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555','axes.labelcolor':'#222','xtick.color':'#333','ytick.color':'#333','legend.frameon':False,'savefig.bbox':'tight','pdf.fonttype':42})
OURS,OURS_T='#C4501F','#ECB89D'; CL,CL_T='#2B4C7E','#AFBFD8'; UN,UN_T='#A3A7AD','#D6D8DB'; RU,RU_T='#5D636C','#B3B8BF'; NEU='#3A3F48'
W1,W2=3.4,6.9
def save(f,n): f.savefig(f'figures/{n}.pdf'); plt.close(f)

# 1 prevalence
f,ax=plt.subplots(figsize=(W1,1.9))
lab=['At least one flaw','No trading costs','Survivorship','In-sample tuning','Same-bar fill'][::-1]; v=[91,70,41,18,18][::-1]
b=ax.barh(lab,v,color=[NEU]*4+['#15181E'],height=0.6)
for y,x in enumerate(v): ax.text(x+1.5,y,f'{x}%',va='center',fontsize=8)
ax.set_xlim(0,105); ax.set_xlabel('Share of the 80 notebooks that trade (%)'); ax.spines['left'].set_visible(False); ax.tick_params(axis='y',length=0)
save(f,'prevalence')

# 2 development history (with tools / code only), round 1
it=['Untrained','SFT-1','SFT-2','SFT-3','GRPO-1','GRPO-2','GRPO-3']
acc_t=[48,60,55,65,76,89,89]; acc_t_ci=[(44,52),(53,68),(48,62),(57,73),(69,83),(82,94),(83,94)]
fa_t=[96,26,80,11,22,7,6]; fa_t_ci=[(91,100),(15,37),(69,89),(4,20),(11,35),(2,15),(0,13)]
acc_c=[59,51,76,79,81,86,83]; acc_c_ci=[(51,68),(50,53),(69,83),(71,85),(74,87),(78,93),(76,90)]
fa_c=[44,96,6,11,6,11,18]; fa_c_ci=[(31,57),(91,100),(0,13),(4,20),(0,11),(4,20),(9,30)]
f,axs=plt.subplots(1,2,figsize=(W2,2.4),sharey=True)
x=np.arange(len(it))
for ax,(a,aci,fa,faci,t) in zip(axs,[(acc_t,acc_t_ci,fa_t,fa_t_ci,'With tools'),(acc_c,acc_c_ci,fa_c,fa_c_ci,'Code only')]):
    ae=np.array([[v-l,h-v] for v,(l,h) in zip(a,aci)]).T; fe=np.array([[v-l,h-v] for v,(l,h) in zip(fa,faci)]).T
    ax.errorbar(x,a,yerr=ae,color=OURS,marker='o',ms=4,capsize=2,lw=1.4,label='Verdict accuracy')
    ax.errorbar(x,fa,yerr=fe,color=NEU,marker='s',ms=3.5,capsize=2,lw=1.2,ls='--',label='False alarms on clean code')
    ax.axhline(95,color=CL,lw=0.8,ls=':'); ax.text(6.3,96.5,'Claude acc.',color=CL,fontsize=7,ha='right')
    ax.set_xticks(x); ax.set_xticklabels(it,rotation=35,ha='right',fontsize=7.5); ax.set_title(t,fontsize=9); ax.set_ylim(-3,105)
axs[0].set_ylabel('%'); f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=7.5,bbox_to_anchor=(0.5,-0.2))
save(f,'devhistory')

# 3 synthetic final comparison
names=['Rules','Untrained','Claude','First-round\nmodel']
tools=[None,50,95,89]; tci=[None,(50,50),(92,99),(83,94)]
code=[95,54,94,83]; cci=[(91,99),(44,62),(90,98),(76,90)]
cols=[RU,UN,CL,OURS]; tints=[RU_T,UN_T,CL_T,OURS_T]
f,ax=plt.subplots(figsize=(W1,2.3)); x=np.arange(4); w=0.36
for i in range(4):
    if tools[i] is not None:
        ax.bar(x[i]-w/2,tools[i],w,color=cols[i],yerr=[[tools[i]-tci[i][0]],[tci[i][1]-tools[i]]],capsize=2,ecolor='#222',error_kw={'lw':0.8})
        ax.text(x[i]-w/2,tci[i][1]+2,tools[i],ha='center',fontsize=7)
    ax.bar(x[i]+w/2 if tools[i] is not None else x[i],code[i],w,color=tints[i],yerr=[[code[i]-cci[i][0]],[cci[i][1]-code[i]]],capsize=2,ecolor='#222',error_kw={'lw':0.8})
    ax.text(x[i]+w/2 if tools[i] is not None else x[i],cci[i][1]+2,code[i],ha='center',fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(names,fontsize=8); ax.set_ylim(0,112); ax.set_ylabel('Verdict accuracy (%)')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#555'),Patch(color='#bbb')],labels=['With tools (solid)','Code only (light)'],fontsize=7,loc='upper center',ncol=2,bbox_to_anchor=(0.5,1.12))
save(f,'synthetic')

# 4 recall by flaw type heatmap (tools; rules code only)
types=['Costs\nmissing','Same-bar\nfill','Lookahead\nshift','Fwd-label\noverlap','Shuffled\nCV','Full-sample\nfit','Hindsight\nuniverse','In-sample\nreport']
rows=['Untrained (tools)','Claude (tools)','First-round (tools)','First-round (code only)','Rules (code only)']
M=np.array([[83,67,33,17,0,0,0,0],[100,33,100,100,100,100,100,100],[58,83,67,83,100,83,67,100],[83,83,100,100,100,83,0,100],[100,100,100,100,100,17,100,100]])
f,ax=plt.subplots(figsize=(W2,2.2))
im=ax.imshow(M,cmap='Oranges',vmin=0,vmax=100,aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]): ax.text(j,i,M[i,j],ha='center',va='center',fontsize=7.5,color='white' if M[i,j]>60 else '#222')
ax.set_xticks(range(len(types))); ax.set_xticklabels(types,fontsize=7.5); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows,fontsize=8)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
save(f,'recall_types')

# 5 publication lag
lab=['Rules, code only','Claude, tools','Claude, code only','First-round, tools','First-round, code only','Untrained'][::-1]
v=[20,19,20,14,18,0][::-1]; c=[RU_T,CL,CL_T,OURS,OURS_T,UN][::-1]
f,ax=plt.subplots(figsize=(W1,2.0)); ax.barh(lab,v,color=c,height=0.6)
for y,xv in enumerate(v): ax.text(xv+0.3,y,f'{xv}/20',va='center',fontsize=7.5)
ax.set_xlim(0,23); ax.set_xlabel('Flawed pairs found (of 20)'); ax.tick_params(axis='y',length=0); ax.spines['left'].set_visible(False)
save(f,'publag')

# 6 real notebooks micro F1 all models with CI
mods=['Claude Sonnet 5.5','R2-SFT (clean examples)','Untrained Qwen3-4B','Fixed rules','R2-GRPO','First-round model']
a121=[65,45,43,41,38,32]; c121=[(56,72),(37,53),(36,50),(32,50),(30,47),(25,39)]
a80=[68,48,47,43,42,40]; c80=[(60,75),(40,55),(39,54),(33,53),(33,51),(32,47)]
cs=[CL,OURS,UN,RU,OURS,OURS]; ts=[CL_T,OURS_T,UN_T,RU_T,OURS_T,OURS_T]
f,ax=plt.subplots(figsize=(W2,2.5)); y=np.arange(len(mods))[::-1]; h=0.36
for i in range(len(mods)):
    ax.barh(y[i]+h/2,a121[i],h,color=cs[i],xerr=[[a121[i]-c121[i][0]],[c121[i][1]-a121[i]]],capsize=2,ecolor='#222',error_kw={'lw':0.8})
    ax.barh(y[i]-h/2,a80[i],h,color=ts[i],xerr=[[a80[i]-c80[i][0]],[c80[i][1]-a80[i]]],capsize=2,ecolor='#222',error_kw={'lw':0.8})
    ax.text(c121[i][1]+1,y[i]+h/2,f'{a121[i]}',va='center',fontsize=7.5); ax.text(c80[i][1]+1,y[i]-h/2,f'{a80[i]}',va='center',fontsize=7.5,color='#555')
ax.set_yticks(y); ax.set_yticklabels(mods,fontsize=8); ax.set_xlim(0,85); ax.set_xlabel('Micro F1 against hand labels (%), 95% bootstrap interval')
ax.legend(handles=[Patch(color='#555'),Patch(color='#bbb')],labels=['All 121 notebooks (solid)','The 80 that trade (light)'],fontsize=7.5,loc='lower right')
ax.tick_params(axis='y',length=0)
save(f,'real')

# 7 precision recall scatter (all 121)
pr={'Claude':(80,54,CL),'R2-SFT':(47,43,OURS),'Untrained':(41,46,UN),'Rules':(47,36,RU),'R2-GRPO':(47,33,OURS),'First-round':(27,40,OURS)}
f,ax=plt.subplots(figsize=(W1,2.4))
for k,(p,r,c) in pr.items():
    ax.scatter(r,p,s=36,color=c,edgecolor='white',zorder=3)
    off={'Claude':(1.2,-1),'R2-SFT':(1.2,1.2),'Untrained':(1.2,-2.8),'Rules':(1.0,2.0),'R2-GRPO':(-1.2,-3.8),'First-round':(1.2,-1)}[k]
    ax.text(r+off[0],p+off[1],k,fontsize=7.5,ha='left' if off[0]>0 else 'right')
for fval in [0.3,0.4,0.5,0.6]:
    rr=np.linspace(fval/2+0.01,0.99,200); pp=fval*rr/(2*rr-fval); m=(pp>0)&(pp<=1)
    ax.plot(rr[m]*100,pp[m]*100,color='#ccc',lw=0.6,zorder=1); 
    yy=(fval*0.6/(2*0.6-fval))*100
    if 20<yy<88: ax.text(60,yy+1,f'F1 = {fval:.1f}',fontsize=6,color='#888')
ax.set_xlim(25,65); ax.set_ylim(20,90); ax.set_xlabel('Micro recall (%)'); ax.set_ylabel('Micro precision (%)')
save(f,'pr')

# 8 per-type F1 real (all 121)
types2=['Costs\nmissing','Same-bar\nfill','Lookahead\nshift','Fwd-label\noverlap','Shuffled\nCV','Full-sample\nfit','In-sample\nreport','Hindsight\nuniverse']
pos=[56,14,3,2,2,4,14,34]
rows2=['Claude','R2-SFT','Untrained','Rules','R2-GRPO','First-round']
F=np.array([[84,27,0,0,100,57,76,37],[72,33,25,0,67,0,42,9],[68,12,0,0,67,21,46,15],[57,13,22,0,80,26,52,11],[61,27,29,0,67,0,40,5],[53,22,0,67,0,32,59,13]])
f,ax=plt.subplots(figsize=(W2,2.3))
ax.imshow(F,cmap='Blues',vmin=0,vmax=100,aspect='auto')
for i in range(F.shape[0]):
    for j in range(F.shape[1]): ax.text(j,i,F[i,j],ha='center',va='center',fontsize=7.5,color='white' if F[i,j]>60 else '#222')
ax.set_xticks(range(8)); ax.set_xticklabels([f'{t}\n(n={p})' for t,p in zip(types2,pos)],fontsize=7); ax.set_yticks(range(6)); ax.set_yticklabels(rows2,fontsize=8)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
save(f,'real_types')

# 9 extractor bars (upper end of base range)
f,ax=plt.subplots(figsize=(W1,2.0)); x=np.arange(2); w=0.36
ax.bar(x-w/2,[21,11],w,color=UN,label='Base Qwen3-4B (upper end of range)'); ax.bar(x+w/2,[97,94],w,color=OURS,label='Fine-tuned')
for xi,v in zip(x-w/2,[21,11]): ax.text(xi,v+2,f'{v}%',ha='center',fontsize=7.5)
for xi,v in zip(x+w/2,[97,94]): ax.text(xi,v+2,f'{v}%',ha='center',fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(['Value recall','Value precision']); ax.set_ylim(0,115); ax.set_ylabel('%'); ax.legend(fontsize=7,loc='upper center',ncol=1,bbox_to_anchor=(0.5,1.18))
save(f,'extractor')
print('ok')
