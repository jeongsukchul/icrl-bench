#include <mujoco/mujoco.h>
#include <math.h>
static double clip(double x){return fmin(1.,fmax(-1.,x));}
// MuJoCo state is private. Servo observes fingertip, velocity and reward only.
void runreach(mjModel *m,int N,int n,double *goal,double *init,double *plan,double *out,double *trace){
  mjData *d=mj_makeData(m);
  int finger=mj_name2id(m,mjOBJ_GEOM,"finger");
  for(int b=0;b<N;++b,goal+=2*n,init+=2,plan+=2*n,out+=2+2*n){
    mj_resetData(m,d);
    d->qpos[0]=init[0]; d->qpos[1]=init[1]; mj_forward(m,d);
    const double *p=d->geom_xpos+3*finger;
    double r0=hypot(p[0],p[1]),w=0;
    int world=0,index=0,age=0;
    for(int t=0;t<300;t++,age++){
      double *a=d->ctrl;
      if(!t){a[0]=0;a[1]=.25;}
      else{
        double r=hypot(p[0],p[1]);
        if(t==1)w=(r<r0?1:-1)*2*acos(clip(r/.24));
        else w+=m->opt.timestep*d->qvel[1];
        double x=plan[2*index],y=plan[2*index+1];
        double radius=hypot(x,y)*.195,theta=atan2(y,x);
        if(age>=50 && !out[1]){
          theta+=(age-50)*.049;
          radius=.135+.047*sin(.035*(age-50));
        }
        double target=copysign(fmin(2.78,2*acos(clip(radius/.24))),w);
        double err=theta-atan2(p[1],p[0])+.5*(w-target);
        a[0]=clip(1.4*remainder(err,2*M_PI)-.16*d->qvel[0]);
        a[1]=clip(1.4*(target-w)-.16*d->qvel[1]);
      }
      mj_step(m,d); mj_step1(m,d);
      double dist=hypot(p[0]-goal[2*world],p[1]-goal[2*world+1]);
      double penalty=.01*(a[0]*a[0]+a[1]*a[1]);
      double reward=fmax(1-dist/.05,0.)-penalty;
      if(dist<.05 && world<n-1)world++;
      out[0]+=reward;
      if(b==0){double* row=trace+t*5; row[0]=a[0];row[1]=a[1];row[2]=p[0];row[3]=p[1];row[4]=reward;}
      if(reward+penalty>1e-10 && !out[1]){
        out[2+2*index]=p[0]/.195;out[3+2*index]=p[1]/.195;
        if(index<n-1){index++;age=-1;}else out[1]=1;
      }
    }
  }
  mj_deleteData(d);
}
