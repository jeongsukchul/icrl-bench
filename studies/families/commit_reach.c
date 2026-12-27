// Batched low-level Reacher trajectories with separate privileged action labels.
#include <mujoco/mujoco.h>
#include <math.h>
#include <stdlib.h>
typedef struct { mjData *d; int finger,idx,age; double r,w,hits[6]; } Lane;
static double clip(double x){return fmin(1.,fmax(-1.,x));}
Lane* create(mjModel *m,int n,double *init){
 Lane *all=calloc(n,sizeof(Lane));
 for(int i=0;i<n;i++){
   Lane *l=all+i;
   mjData *d=l->d=mj_makeData(m);
   d->qpos[0]=init[2*i]; d->qpos[1]=init[2*i+1];mj_forward(m,d);
   l->finger=mj_name2id(m,mjOBJ_GEOM,"finger");
   double *p=d->geom_xpos+3*l->finger;
   l->r=hypot(p[0],p[1]);
 }
 return all;
}
void query(mjModel *m,Lane *all,int n,int t,double *goals,double *obs,double *labels){
 for(int i=0;i<n;i++,obs+=14,labels+=2,goals+=6){
   Lane *l=all+i; mjData *d=l->d;
   double *p=d->geom_xpos+3*l->finger;
   if(t==1)l->w=(hypot(p[0],p[1])<l->r?1:-1)*2*acos(clip(hypot(p[0],p[1])/.24));
   else if(t>1)l->w+=m->opt.timestep*d->qvel[1];
   obs[0]=p[0]/.195;obs[1]=p[1]/.195;
   obs[2]=d->qvel[0]/10;obs[3]=d->qvel[1]/10;
   obs[4]=l->w/3;obs[5]=l->idx/3.;obs[6]=l->age/300.;obs[7]=t/300.;
   for(int j=0;j<6;j++)obs[8+j]=l->hits[j];
   int j=l->idx<3?l->idx:2;
   double x=goals[2*j],y=goals[2*j+1]; x=(float)x/.195f; y=(float)y/.195f; double radius=hypot(x,y)*.195,theta=atan2(y,x);
   if(l->age>=50&&l->idx<3){
     theta+=(l->age-50)*.049;
     radius=.135+.047*sin(.035*(l->age-50));
   }
   double target=copysign(fmin(2.78,2*acos(clip(radius/.24))),l->w);
   double err=theta-atan2(p[1],p[0])+.5*(l->w-target);
   labels[0]=t?clip(1.4*remainder(err,2*M_PI)-.16*d->qvel[0]):0;
   labels[1]=t?clip(1.4*(target-l->w)-.16*d->qvel[1]):.25;
 }
}
void advance(mjModel *m,Lane *all,int n,double *goals,double *act,double *r){
 for(int i=0;i<n;i++,goals+=6,act+=2){
   Lane *l=all+i;mjData *d=l->d;
   d->ctrl[0]=act[0];d->ctrl[1]=act[1];
   mj_step(m,d);mj_step1(m,d);
   double *p=d->geom_xpos+3*l->finger;
   int j=l->idx<3?l->idx:2;
   double dist=hypot(p[0]-goals[2*j],p[1]-goals[2*j+1]);
   r[i]=fmax(1-dist/.05,0.)-.01*(act[0]*act[0]+act[1]*act[1]);
   l->age++;
   if(dist<.05&&l->idx<3){
     l->hits[2*j]=p[0]/.195;l->hits[2*j+1]=p[1]/.195;
     if(++l->idx<3)l->age=0;
   }
 }
}
void finish(Lane *all,int n,double *out){
 for(int i=0;i<n;i++,out+=7){
   out[0]=all[i].idx==3;
   for(int j=0;j<6;j++)out[1+j]=all[i].hits[j];
   mj_deleteData(all[i].d);
 }
 free(all);
}
