#include <math.h>
#include <string.h>
typedef int (*F)(double*);
long find_left(const double*a,long n,double x){long lo=0,hi=n;while(lo<hi){long m=(lo+hi)/2;if(a[m]<x)lo=m+1;else hi=m;}return lo;}
long find_right(const double*a,long n,double x){long lo=0,hi=n;while(lo<hi){long m=(lo+hi)/2;if(x<a[m])hi=m;else lo=m+1;}return lo;}
static double fpm(double M,double g){return sqrt(g)*M/pow(1.0+0.5*(g-1.0)*M*M,(g+1.0)/(2.0*(g-1.0)));}
double mach_fp(double FP,double g,double low,double high){for(int k=0;k<80;k++){double mid=0.5*(low+high),v=fpm(mid,g);
 if(v<FP){if(high<=1.0)low=mid;else high=mid;}else{if(high<=1.0)high=mid;else low=mid;}}return 0.5*(low+high);}
/* comps: nvar[c] variants at fn[c*MAXV + v]; blocks: list of [start,count,cyclic]; order: comp ids */
#define MAXV 64
typedef struct{int nblocks;int*blocks;int*order;int*nvar;F*fn;int*cw_start;int*cw;int nunk;int*uslot;int nrow;int*rslot;long evals;long cyc;}P;
static int run(P*p,int c,double*w){int n=p->nvar[c];F*f=p->fn+c*MAXV;if(n&&!f[0](w))return 0;for(int v=1;v<n;v++)if(!f[v](w)){F t=f[v];f[v]=f[v-1];f[v-1]=t;return 0;}return 1;}
int eval(P*p,double*w,const double*x,double*r){p->evals++;
 for(int i=0;i<p->nunk;i++)w[p->uslot[i]]=x[i];
 for(int b=0;b<p->nblocks;b++){int s=p->blocks[3*b],n=p->blocks[3*b+1],cy=p->blocks[3*b+2];
  if(!cy){for(int k=0;k<n;k++)if(run(p,p->order[s+k],w))return 1+p->order[s+k];continue;}
  int a=p->cw_start[b],m=p->cw_start[b+1]-a;double old[m+1];for(int i=0;i<m;i++)old[i]=w[p->cw[a+i]];
  int pass;for(pass=0;pass<5;pass++){p->cyc++;for(int k=0;k<n;k++)if(run(p,p->order[s+k],w))return 1+p->order[s+k];
   double ch=0;for(int i=0;i<m;i++){double z=w[p->cw[a+i]],d=fabs(z-old[i])/fmax(fabs(z),1.0);if(d>ch)ch=d;old[i]=z;}if(ch<1e-10)break;}
  if(pass==5)return -1;}
 for(int i=0;i<p->nrow;i++)r[i]=w[p->rslot[i]];return 0;}
int jac(P*p,double*w,const double*x,const double*r0,int nc,const int*cs,const int*cols,const unsigned char*pat,double*J,double*t,double*r){
 double st=cbrt(2.220446049250313e-16);int n=p->nunk,m=p->nrow;double h[n];
 for(int c=0;c<nc;c++){memcpy(t,x,n*8);for(int k=cs[c];k<cs[c+1];k++){int j=cols[k];t[j]=x[j]+st*fmax(fabs(x[j]),1.0);h[j]=t[j]-x[j];}
  int e=eval(p,w,t,r);if(e)return e;for(int k=cs[c];k<cs[c+1];k++){int j=cols[k];for(int i=0;i<m;i++)if(pat[i*n+j])J[i*n+j]=(r[i]-r0[i])/h[j];}}
 return 0;}
/* ---- one implicit step: modified Newton with a kept matrix ---- */
static int lu(int n,double*A,int*pv){for(int c=0;c<n;c++){int p=c;for(int r=c+1;r<n;r++)if(fabs(A[r*n+c])>fabs(A[p*n+c]))p=r;pv[c]=p;if(A[p*n+c]==0)return 1;
 if(p!=c)for(int j=0;j<n;j++){double t=A[c*n+j];A[c*n+j]=A[p*n+j];A[p*n+j]=t;}
 for(int r=c+1;r<n;r++){double m=A[r*n+c]/=A[c*n+c];if(m!=0)for(int j=c+1;j<n;j++)A[r*n+j]-=m*A[c*n+j];}}return 0;}
static void lus(int n,const double*A,const int*pv,double*b){for(int c=0;c<n;c++){double t=b[c];b[c]=b[pv[c]];b[pv[c]]=t;}
 for(int r=1;r<n;r++){double s=b[r];for(int j=0;j<r;j++)s-=A[r*n+j]*b[j];b[r]=s;}
 for(int r=n-1;r>=0;r--){double s=b[r];for(int j=r+1;j<n;j++)s-=A[r*n+j]*b[j];b[r]=s/A[r*n+r];}}
typedef struct{double*J;double*LU;int*pv;double*cs;double*rs;unsigned char*alg;int have;int nc;int*cst;int*cols;unsigned char*pat;long builds;long iters;}M;
int nstep(P*p,M*m,double*w,double*x,double tol){int n=p->nunk;double r[n],rt[n],xt[n],t[n],d[n];
 int e=eval(p,w,x,r);if(e)return e;int fresh=0;
 for(int it=0;it<40;it++){
  if(!m->have){memset(m->J,0,8*n*n);e=jac(p,w,x,r,m->nc,m->cst,m->cols,m->pat,m->J,t,rt);if(e)return e;m->builds++;
   for(int j=0;j<n;j++)m->cs[j]=fmax(fabs(x[j]),1.0);
   for(int i=0;i<n;i++){double q=0;for(int j=0;j<n;j++)q=fmax(q,fabs(m->J[i*n+j]*m->cs[j]));m->rs[i]=(m->alg[i]&&q>1e-10)?q:1.0;}
   for(int i=0;i<n;i++)for(int j=0;j<n;j++)m->LU[i*n+j]=m->J[i*n+j]*m->cs[j]/m->rs[i];
   if(lu(n,m->LU,m->pv))return -2;m->have=1;fresh=1;}
  double nr=0;for(int i=0;i<n;i++)nr=fmax(nr,fabs(r[i]/m->rs[i]));
  if(nr<=tol){e=eval(p,w,x,r);return e;}
  m->iters++;for(int i=0;i<n;i++)d[i]=-r[i]/m->rs[i];lus(n,m->LU,m->pv,d);
  for(int j=0;j<n;j++)xt[j]=x[j]+d[j]*m->cs[j];
  e=eval(p,w,xt,rt);if(e)return e;double nt=0;for(int i=0;i<n;i++)nt=fmax(nt,fabs(rt[i]/m->rs[i]));
  if(!(nt<nr)){if(fresh)return -3;m->have=0;continue;}
  memcpy(x,xt,8*n);memcpy(r,rt,8*n);if(nt>tol&&nt>0.2*nr&&!fresh)m->have=0;fresh=0;}
 return -4;}
void loop(P*p,double*w,const double*x,double*r,long n){for(long k=0;k<n;k++)eval(p,w,x,r);}
/* fixed steps with linear prediction, recording the unknowns */
long march(P*p,M*m,double*w,double*x,double*xp,long steps,double tol,int nh,const int*src,const int*dst,int tslot,double t0,double dt,double*rec){int n=p->nunk;double g[n];
 for(long s=0;s<steps;s++){if(tslot>=0)w[tslot]=t0+(s+1)*dt;for(int i=0;i<n;i++)g[i]=2*x[i]-xp[i];
  int e=nstep(p,m,w,g,tol);if(e){for(int i=0;i<n;i++)g[i]=x[i];m->have=0;e=nstep(p,m,w,g,tol);if(e)return -(s+1);}
  for(int i=0;i<n;i++){xp[i]=x[i];x[i]=g[i];}for(int i=0;i<nh;i++)w[dst[i]]=w[src[i]];memcpy(rec+s*n,x,8*n);}
 return steps;}
