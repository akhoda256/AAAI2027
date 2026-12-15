import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"font.family":"serif","axes.linewidth":0.8, "pdf.fonttype":42,"ps.fonttype":42})

alpha=np.linspace(2,7,300); beta=alpha/(alpha-1)
fig,ax=plt.subplots(1,2,figsize=(7.0,2.7))

# Left: consistency vs robustness frontier
ax[0].plot(alpha,beta,'-',lw=2,color="#1f5fa8",label=r"optimal frontier $\beta=\alpha/(\alpha-1)$")
ax[0].plot(alpha,alpha,'--',lw=1.3,color="#c04a3b",label=r"first-certifiable $R_\alpha^0$ ($\beta=\alpha$)")
# verified numeric points
av=[2,3,4,5]; bv=[1.975,1.485,1.321,1.239]
ax[0].plot(av,bv,'o',ms=5,color="#1f5fa8",zorder=5,label="robust-wait (measured)")
ax[0].set_xlabel(r"robustness $\alpha$"); ax[0].set_ylabel(r"consistency $\beta$")
ax[0].set_xlim(2,7); ax[0].set_ylim(1,7);
ax[0].legend(
    fontsize=7.2,
    frameon=False,
    loc="upper left",
    bbox_to_anchor=(0.01, 0.99),
    borderaxespad=0,
)
#ax[0].legend(fontsize=7.2,frameon=False,loc="upper right")
ax[0].set_title("Consistency\u2013robustness frontier",fontsize=9.5)
ax[0].fill_between(alpha,beta,alpha,color="#1f5fa8",alpha=0.07)

# Right: EMPIRICAL mechanism -- on the Prop.1 plateau/drop family with a correct
# prediction, immediate certified commitment (R^0) pays up to alpha, while robust-wait
# recovers the optimum. Shows WAITING (not just certification) creates the gain.
W=np.load("waiting_rows.npy")           # rows: alpha, R0mean, R0max, Rwmean, Rwmax
al=W[:,0]; r0=W[:,1]; rw=W[:,3]
x=np.arange(len(al)); w=0.36
ax[1].bar(x-w/2, r0, w, color="#c04a3b", label=r"first-certifiable $R_\alpha^{0}$")
ax[1].bar(x+w/2, rw, w, color="#1f5fa8", label=r"robust-wait $R_\alpha$")
ax[1].axhline(1.0, ls=":", lw=1.0, color="0.35")
# for i,a in enumerate(al):
#     ax[1].annotate(fr"$\to\alpha$", xy=(x[i]-w/2, r0[i]), xytext=(x[i]-w/2, r0[i]+0.06),
#                    ha="center", fontsize=6.8, color="#c04a3b")
ax[1].set_xticks(x); ax[1].set_xticklabels([fr"$\alpha={int(a)}$" for a in al])
ax[1].set_ylabel(r"mean competitive ratio"); ax[1].set_ylim(0.9,)
ax[1].set_xlabel(r"robustness $\alpha$");
ax[1].set_title("Waiting vs. committing (Prop. 2 family)",fontsize=8.6)
ax[1].legend(fontsize=7.2,frameon=False,loc="upper left")

for a in ax: a.grid(True,alpha=0.25,lw=0.5)
plt.tight_layout(); plt.savefig("fig_frontier.pdf",bbox_inches="tight"); print("saved fig_frontier.pdf")
