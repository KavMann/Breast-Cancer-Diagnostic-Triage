from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
parser = argparse.ArgumentParser(description="Plot Figure 9 from the outputs of patient_analysis.py")
parser.add_argument("results", type=Path)
root = parser.parse_args().results
ci=pd.read_csv(root/'paired_intervals.csv',index_col=0)
w=pd.read_csv(root/'workload.csv').pivot(index='budget',columns='policy',values='weighted_error')
delta=w['Learned gate']-w['Asymmetric priority']
fig,ax=plt.subplots(figsize=(8.1,1.78),layout='constrained')
ax.axvline(0,ls='--',lw=1,color='#505b63')
for y,key,c in [(1,'image','#12627a'),(0,'patient','#995022')]:
 v=delta[key];lo,hi=ci.loc[key];ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',color=c,capsize=4,lw=2,markersize=6)
 ax.annotate(f'{v:+d}',(v,y),xytext=(0,8),textcoords='offset points',ha='center',weight='bold',color=c,fontsize=10)
ax.set_yticks([0,1],['43 patients','75 images']);ax.set_ylim(-.46,1.65);ax.set_xlim(-60,110);ax.set_xticks([-50,-25,0,25,50,75,100]);ax.set_xlabel('Difference in retained weighted error (learned minus asymmetric)')
ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.grid(axis='x',alpha=.14)
fig.savefig(root/'patient_uncertainty.png',dpi=210)
